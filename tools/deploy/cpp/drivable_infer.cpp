#include "drivable_infer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>

#include <dnn/hb_dnn.h>
#include <dnn/hb_dnn_ext.h>
#include <hb_sys.h>
#include <opencv2/dnn.hpp>

namespace {

struct DnnContext {
  hbPackedDNNHandle_t packed_handle = nullptr;
  hbDNNHandle_t model_handle = nullptr;
  hbDNNTensor input_tensor;
  std::vector<hbDNNTensor> output_tensors;
};

inline int64_t DimAt(const hbDNNTensorProperties& prop, int idx) {
  if (idx < 0 || idx >= prop.validShape.numDimensions) {
    return 0;
  }
  return prop.validShape.dimensionSize[idx];
}

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<int> NmsXYXY(const std::vector<cv::Rect2f>& boxes, const std::vector<float>& scores,
                         float iou_thres, int max_det) {
  std::vector<int> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });

  std::vector<int> keep;
  keep.reserve(std::min<int>(max_det, order.size()));
  while (!order.empty() && static_cast<int>(keep.size()) < max_det) {
    int i = order.front();
    keep.push_back(i);
    if (order.size() == 1) {
      break;
    }
    std::vector<int> rest(order.begin() + 1, order.end());
    std::vector<int> next;
    next.reserve(rest.size());
    for (int j : rest) {
      const auto& a = boxes[i];
      const auto& b = boxes[j];
      float x1 = std::max(a.x, b.x);
      float y1 = std::max(a.y, b.y);
      float x2 = std::min(a.x + a.width, b.x + b.width);
      float y2 = std::min(a.y + a.height, b.y + b.height);
      float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
      float area_a = std::max(0.0f, a.width) * std::max(0.0f, a.height);
      float area_b = std::max(0.0f, b.width) * std::max(0.0f, b.height);
      float iou = inter / (area_a + area_b - inter + 1e-9f);
      if (iou <= iou_thres) {
        next.push_back(j);
      }
    }
    order.swap(next);
  }
  return keep;
}

cv::Mat ToHWCFloat(const hbDNNTensor& tensor, const DrivableInfer::TensorInfo& info,
                   const std::string& output_layout) {
  const auto* ptr = reinterpret_cast<const float*>(tensor.sysMem[0].virAddr);
  int h = info.h;
  int w = info.w;
  int c = info.c;

  cv::Mat out;
  if (output_layout == "nchw") {
    cv::Mat nchw(c, h * w, CV_32F, const_cast<float*>(ptr));
    std::vector<cv::Mat> chans;
    chans.reserve(c);
    for (int i = 0; i < c; ++i) {
      cv::Mat ch(h, w, CV_32F, nchw.ptr<float>(i));
      chans.push_back(ch.clone());
    }
    cv::merge(chans, out);
  } else if (output_layout == "nhwc") {
    cv::Mat nhwc(h, w, CV_32FC(c), const_cast<float*>(ptr));
    out = nhwc.clone();
  } else {
    // auto: try nchw if c is small
    if (c > 0 && c <= 64) {
      cv::Mat nchw(c, h * w, CV_32F, const_cast<float*>(ptr));
      std::vector<cv::Mat> chans;
      chans.reserve(c);
      for (int i = 0; i < c; ++i) {
        cv::Mat ch(h, w, CV_32F, nchw.ptr<float>(i));
        chans.push_back(ch.clone());
      }
      cv::merge(chans, out);
    } else {
      cv::Mat nhwc(h, w, CV_32FC(c), const_cast<float*>(ptr));
      out = nhwc.clone();
    }
  }
  return out;
}

}  // namespace

DrivableInfer::DrivableInfer(const DrivableConfig& cfg) : cfg_(cfg) {}

DrivableInfer::~DrivableInfer() {
  if (ctx_) {
    auto* ctx = reinterpret_cast<DnnContext*>(ctx_);
    for (auto& t : ctx->output_tensors) {
      if (t.sysMem[0].virAddr) {
        hbSysFreeMem(&(t.sysMem[0]));
      }
    }
    if (ctx->input_tensor.sysMem[0].virAddr) {
      hbSysFreeMem(&(ctx->input_tensor.sysMem[0]));
    }
    if (ctx->model_handle) {
      hbDNNRelease(ctx->model_handle);
    }
    if (ctx->packed_handle) {
      hbDNNRelease(ctx->packed_handle);
    }
    delete ctx;
    ctx_ = nullptr;
  }
}

bool DrivableInfer::Init() {
  auto* ctx = new DnnContext();
  ctx_ = ctx;

  if (hbDNNInitializeFromFiles(&ctx->packed_handle, cfg_.model_path.c_str()) != 0) {
    return false;
  }

  const char** names = nullptr;
  int name_count = 0;
  if (hbDNNGetModelNameList(&names, &name_count, ctx->packed_handle) != 0 || name_count <= 0) {
    return false;
  }
  if (hbDNNGetModelHandle(&ctx->model_handle, ctx->packed_handle, names[0]) != 0) {
    return false;
  }

  hbDNNTensorProperties input_props;
  hbDNNGetInputTensorProperties(&input_props, ctx->model_handle, 0);
  input_info_.n = static_cast<int>(DimAt(input_props, 0));
  input_info_.dtype = static_cast<int>(input_props.tensorType);
  input_info_.layout = (input_props.tensorLayout == HB_DNN_LAYOUT_NHWC) ? "nhwc" : "nchw";

  output_layout_ = cfg_.output_layout;
  input_layout_ = cfg_.input_layout;
  if (input_layout_ == "auto") {
    input_layout_ = input_info_.layout;
  }
  if (input_layout_ == "nhwc") {
    input_h_ = static_cast<int>(DimAt(input_props, 1));
    input_w_ = static_cast<int>(DimAt(input_props, 2));
    input_info_.c = static_cast<int>(DimAt(input_props, 3));
  } else {
    input_h_ = static_cast<int>(DimAt(input_props, 2));
    input_w_ = static_cast<int>(DimAt(input_props, 3));
    input_info_.c = static_cast<int>(DimAt(input_props, 1));
  }
  if (input_info_.c != 3) {
    return false;
  }

  int output_count = 0;
  hbDNNGetOutputCount(&output_count, ctx->model_handle);
  output_infos_.resize(output_count);
  ctx->output_tensors.resize(output_count);
  for (int i = 0; i < output_count; ++i) {
    hbDNNTensorProperties prop;
    hbDNNGetOutputTensorProperties(&prop, ctx->model_handle, i);
    output_infos_[i].n = static_cast<int>(DimAt(prop, 0));
    output_infos_[i].c = static_cast<int>(DimAt(prop, 1));
    output_infos_[i].h = static_cast<int>(DimAt(prop, 2));
    output_infos_[i].w = static_cast<int>(DimAt(prop, 3));
    output_infos_[i].dtype = static_cast<int>(prop.tensorType);
    output_infos_[i].layout = (prop.tensorLayout == HB_DNN_LAYOUT_NHWC) ? "nhwc" : "nchw";

    hbDNNTensor& out = ctx->output_tensors[i];
    out.properties = prop;
    hbSysAllocCachedMem(&(out.sysMem[0]), prop.alignedByteSize);
  }

  ctx->input_tensor.properties = input_props;
  hbSysAllocCachedMem(&(ctx->input_tensor.sysMem[0]), input_props.alignedByteSize);

  dfl_weights_.resize(cfg_.reg);
  for (int i = 0; i < cfg_.reg; ++i) {
    dfl_weights_[i] = static_cast<float>(i);
  }

  grids_.clear();
  for (int stride : cfg_.strides) {
    int gh = input_h_ / stride;
    int gw = input_w_ / stride;
    std::vector<cv::Point2f> grid;
    grid.reserve(gh * gw);
    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) {
        grid.emplace_back(x + 0.5f, y + 0.5f);
      }
    }
    grids_.push_back(std::move(grid));
  }

  return true;
}

cv::Mat DrivableInfer::LetterboxBgr(const cv::Mat& bgr, LetterboxMeta* meta) const {
  int oh = bgr.rows;
  int ow = bgr.cols;
  int in_h = input_h_;
  int in_w = input_w_;
  float r = std::min(static_cast<float>(in_w) / ow, static_cast<float>(in_h) / oh);
  int new_w = static_cast<int>(std::round(ow * r));
  int new_h = static_cast<int>(std::round(oh * r));
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  int pad_w = in_w - new_w;
  int pad_h = in_h - new_h;
  int left = pad_w / 2;
  int top = pad_h / 2;

  cv::Mat canvas(in_h, in_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(canvas(cv::Rect(left, top, new_w, new_h)));

  if (meta) {
    meta->orig_h = oh;
    meta->orig_w = ow;
    meta->in_h = in_h;
    meta->in_w = in_w;
    meta->new_h = new_h;
    meta->new_w = new_w;
    meta->pad_left = left;
    meta->pad_top = top;
    meta->scale = r;
  }
  return canvas;
}

bool DrivableInfer::PreprocessFeaturemap(const cv::Mat& bgr, cv::Mat* blob, LetterboxMeta* meta) const {
  if (!blob) {
    return false;
  }
  cv::Mat lb = LetterboxBgr(bgr, meta);
  cv::Mat input;
  if (input_layout_ == "nhwc") {
    cv::cvtColor(lb, input, cv::COLOR_BGR2RGB);
    input.convertTo(input, CV_32F, 1.0 / 255.0);
  } else {
    cv::dnn::blobFromImage(lb, input, 1.0 / 255.0, cv::Size(input_w_, input_h_),
                           cv::Scalar(), true, false, CV_32F);
  }
  *blob = input.clone();
  return true;
}

bool DrivableInfer::Forward(const cv::Mat& blob) {
  auto* ctx = reinterpret_cast<DnnContext*>(ctx_);
  if (!ctx) {
    return false;
  }
  if (blob.empty()) {
    return false;
  }
  std::memcpy(ctx->input_tensor.sysMem[0].virAddr, blob.data, blob.total() * blob.elemSize());
  hbSysFlushMem(&(ctx->input_tensor.sysMem[0]), HB_SYS_MEM_CACHE_CLEAN);

  hbDNNInferCtrlParam ctrl_param;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl_param);
  hbDNNTaskHandle_t task = nullptr;
  if (hbDNNInfer(&task, ctx->output_tensors.data(), &ctx->input_tensor, ctx->model_handle, &ctrl_param) != 0) {
    return false;
  }
  if (hbDNNWaitTaskDone(task, 0) != 0) {
    hbDNNReleaseTask(task);
    return false;
  }
  hbDNNReleaseTask(task);

  outputs_.clear();
  outputs_.reserve(ctx->output_tensors.size());
  for (size_t i = 0; i < ctx->output_tensors.size(); ++i) {
    hbSysFlushMem(&(ctx->output_tensors[i].sysMem[0]), HB_SYS_MEM_CACHE_INVALIDATE);
    const auto& info = output_infos_[i];
    std::string layout = output_layout_;
    if (layout == "auto") {
      layout = output_infos_[i].layout;
    }
    outputs_.push_back(ToHWCFloat(ctx->output_tensors[i], info, layout));
  }
  return true;
}

cv::Mat DrivableInfer::ApplyPostFilters(const cv::Mat& prob) {
  cv::Mat prob_f = prob;
  if (cfg_.temporal_alpha > 0.0f) {
    if (prev_prob_.empty()) {
      prev_prob_ = prob_f.clone();
    } else {
      prob_f = cfg_.temporal_alpha * prev_prob_ + (1.0f - cfg_.temporal_alpha) * prob_f;
      prev_prob_ = prob_f.clone();
    }
  }

  cv::Mat mask_high = prob_f >= cfg_.mask_thres;
  cv::Mat mask;
  if (cfg_.mask_thres_low > 0.0f && cfg_.mask_thres_low < cfg_.mask_thres) {
    cv::Mat mask_low = prob_f >= cfg_.mask_thres_low;
    if (prev_mask_.empty()) {
      mask = mask_high;
    } else {
      cv::Mat prev_bool = prev_mask_ > 0;
      mask = mask_high | (prev_bool & mask_low);
    }
    prev_mask_ = mask.clone();
  } else {
    mask = mask_high;
  }

  cv::Mat mask_u8;
  mask.convertTo(mask_u8, CV_8U, 255.0);

  if (cfg_.morph_kernel > 1) {
    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                          cv::Size(cfg_.morph_kernel, cfg_.morph_kernel));
    cv::morphologyEx(mask_u8, mask_u8, cv::MORPH_CLOSE, k);
  }
  if (cfg_.min_area > 0) {
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(mask_u8, labels, stats, centroids);
    cv::Mat keep = cv::Mat::zeros(mask_u8.size(), CV_8U);
    for (int i = 1; i < n; ++i) {
      int area = stats.at<int>(i, cv::CC_STAT_AREA);
      if (area >= cfg_.min_area) {
        keep.setTo(255, labels == i);
      }
    }
    mask_u8 = keep;
  }
  return mask_u8;
}

bool DrivableInfer::PostprocessBinary(const LetterboxMeta& meta, cv::Mat* mask_u8, cv::Mat* prob_out) {
  if (outputs_.size() != 10) {
    return false;
  }
  const cv::Mat& cls8 = outputs_[0];
  const cv::Mat& box8 = outputs_[1];
  const cv::Mat& mc8 = outputs_[2];
  const cv::Mat& cls16 = outputs_[3];
  const cv::Mat& box16 = outputs_[4];
  const cv::Mat& mc16 = outputs_[5];
  const cv::Mat& cls32 = outputs_[6];
  const cv::Mat& box32 = outputs_[7];
  const cv::Mat& mc32 = outputs_[8];
  const cv::Mat& proto = outputs_[9];

  std::vector<cv::Rect2f> all_boxes;
  std::vector<float> all_scores;
  std::vector<std::vector<float>> all_mc;

  float conf_raw = -std::log(1.0f / cfg_.score_thres - 1.0f);
  auto process_head = [&](const cv::Mat& cls, const cv::Mat& box, const cv::Mat& mc,
                          int stride, const std::vector<cv::Point2f>& grid) {
    int gh = cls.rows;
    int gw = cls.cols;
    int C = cls.channels();
    int reg = cfg_.reg;
    const float* cls_ptr = reinterpret_cast<const float*>(cls.data);
    const float* box_ptr = reinterpret_cast<const float*>(box.data);
    const float* mc_ptr = reinterpret_cast<const float*>(mc.data);
    int total = gh * gw;

    for (int i = 0; i < total; ++i) {
      const float* cls_cell = cls_ptr + i * C;
      float max_logit = cls_cell[0];
      int cid = 0;
      if (C > 1) {
        max_logit = cls_cell[0];
        for (int k = 1; k < C; ++k) {
          if (cls_cell[k] > max_logit) {
            max_logit = cls_cell[k];
            cid = k;
          }
        }
      }
      if (max_logit < conf_raw) {
        continue;
      }
      if (std::find(cfg_.road_ids.begin(), cfg_.road_ids.end(), cid) == cfg_.road_ids.end()) {
        continue;
      }
      float score = Sigmoid(max_logit);

      const float* box_cell = box_ptr + i * 4 * reg;
      float ltrb[4] = {0};
      for (int side = 0; side < 4; ++side) {
        const float* dist = box_cell + side * reg;
        float maxv = dist[0];
        for (int j = 1; j < reg; ++j) {
          maxv = std::max(maxv, dist[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < reg; ++j) {
          sum += std::exp(dist[j] - maxv);
        }
        float expv = 0.0f;
        for (int j = 0; j < reg; ++j) {
          float prob = std::exp(dist[j] - maxv) / sum;
          expv += prob * dfl_weights_[j];
        }
        ltrb[side] = expv;
      }
      const auto& g = grid[i];
      float x1 = (g.x - ltrb[0]) * stride;
      float y1 = (g.y - ltrb[1]) * stride;
      float x2 = (g.x + ltrb[2]) * stride;
      float y2 = (g.y + ltrb[3]) * stride;
      x1 = std::max(0.0f, std::min(x1, static_cast<float>(input_w_ - 1)));
      y1 = std::max(0.0f, std::min(y1, static_cast<float>(input_h_ - 1)));
      x2 = std::max(0.0f, std::min(x2, static_cast<float>(input_w_ - 1)));
      y2 = std::max(0.0f, std::min(y2, static_cast<float>(input_h_ - 1)));

      cv::Rect2f rect(x1, y1, x2 - x1, y2 - y1);
      all_boxes.push_back(rect);
      all_scores.push_back(score);

      const float* mc_cell = mc_ptr + i * cfg_.mc;
      all_mc.emplace_back(mc_cell, mc_cell + cfg_.mc);
    }
  };

  process_head(cls8, box8, mc8, cfg_.strides[0], grids_[0]);
  process_head(cls16, box16, mc16, cfg_.strides[1], grids_[1]);
  process_head(cls32, box32, mc32, cfg_.strides[2], grids_[2]);

  if (all_boxes.empty()) {
    cv::Mat prob = cv::Mat::zeros(meta.orig_h, meta.orig_w, CV_32F);
    if (prob_out) {
      *prob_out = prob;
    }
    if (mask_u8) {
      *mask_u8 = ApplyPostFilters(prob);
    }
    return true;
  }

  std::vector<int> keep = NmsXYXY(all_boxes, all_scores, cfg_.nms_thres, 300);
  cv::Mat prob_union = cv::Mat::zeros(meta.orig_h, meta.orig_w, CV_32F);

  int mh = proto.rows;
  int mw = proto.cols;
  int mc = proto.channels();
  cv::Mat proto_2d = proto.reshape(1, mh * mw); // (mh*mw, mc)

  float x_scale = static_cast<float>(mw) / input_w_;
  float y_scale = static_cast<float>(mh) / input_h_;

  for (int idx : keep) {
    const auto& rect = all_boxes[idx];
    const auto& coeff = all_mc[idx];

    cv::Mat coeff_mat(mc, 1, CV_32F);
    for (int i = 0; i < mc; ++i) {
      coeff_mat.at<float>(i, 0) = coeff[i];
    }
    cv::Mat mask_vec = proto_2d * coeff_mat;
    cv::Mat mask = mask_vec.reshape(1, mh);
    cv::Mat exp_neg;
    cv::exp(-mask, exp_neg);
    cv::Mat prob_m = 1.0 / (1.0 + exp_neg);

    int x1p = static_cast<int>(std::floor(rect.x * x_scale));
    int y1p = static_cast<int>(std::floor(rect.y * y_scale));
    int x2p = static_cast<int>(std::ceil((rect.x + rect.width) * x_scale));
    int y2p = static_cast<int>(std::ceil((rect.y + rect.height) * y_scale));
    x1p = std::max(0, std::min(x1p, mw));
    y1p = std::max(0, std::min(y1p, mh));
    x2p = std::max(0, std::min(x2p, mw));
    y2p = std::max(0, std::min(y2p, mh));

    if (x2p > x1p && y2p > y1p) {
      cv::Mat crop = cv::Mat::zeros(prob_m.size(), prob_m.type());
      prob_m(cv::Rect(x1p, y1p, x2p - x1p, y2p - y1p)).copyTo(
          crop(cv::Rect(x1p, y1p, x2p - x1p, y2p - y1p)));
      prob_m = crop;
    }

    cv::Mat prob_in;
    cv::resize(prob_m, prob_in, cv::Size(meta.in_w, meta.in_h), 0, 0, cv::INTER_LINEAR);

    cv::Rect roi(meta.pad_left, meta.pad_top, meta.new_w, meta.new_h);
    cv::Mat prob_crop = prob_in(roi);
    cv::Mat prob;
    cv::resize(prob_crop, prob, cv::Size(meta.orig_w, meta.orig_h), 0, 0, cv::INTER_LINEAR);

    prob_union = cv::max(prob_union, prob);
  }

  if (prob_out) {
    *prob_out = prob_union;
  }
  if (mask_u8) {
    *mask_u8 = ApplyPostFilters(prob_union);
  }
  return true;
}

bool DrivableInfer::Infer(const cv::Mat& bgr, cv::Mat* mask_u8, cv::Mat* overlay, cv::Mat* prob_out) {
  if (!ctx_) {
    return false;
  }
  LetterboxMeta meta;
  cv::Mat blob;
  if (!PreprocessFeaturemap(bgr, &blob, &meta)) {
    return false;
  }

  if (!Forward(blob)) {
    return false;
  }

  cv::Mat prob;
  if (!PostprocessBinary(meta, mask_u8, &prob)) {
    return false;
  }

  if (overlay && mask_u8 && !mask_u8->empty()) {
    cv::Mat mask_color(bgr.size(), bgr.type(), cv::Scalar(0, 0, 0));
    std::vector<cv::Mat> chans;
    cv::split(mask_color, chans);
    chans[1] = *mask_u8;
    cv::merge(chans, mask_color);
    cv::addWeighted(bgr, 1.0, mask_color, 0.45, 0.0, *overlay);
  }
  if (prob_out) {
    *prob_out = prob;
  }
  return true;
}
