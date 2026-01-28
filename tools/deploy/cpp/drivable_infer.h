#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

struct LetterboxMeta {
  int orig_w = 0;
  int orig_h = 0;
  int in_w = 0;
  int in_h = 0;
  int new_w = 0;
  int new_h = 0;
  int pad_left = 0;
  int pad_top = 0;
  float scale = 1.0f;
};

struct DrivableConfig {
  std::string model_path;
  int classes_num = 1;
  int reg = 16;
  int mc = 32;
  std::vector<int> strides = {8, 16, 32};
  float score_thres = 0.25f;
  float nms_thres = 0.7f;
  float mask_thres = 0.35f;
  float mask_thres_low = 0.0f;
  float temporal_alpha = 0.0f;
  int min_area = 0;
  int morph_kernel = 0;
  int topk = 3000;
  std::vector<int> road_ids = {0};
  std::string input_layout = "auto"; // auto|nchw|nhwc
  std::string output_layout = "auto"; // auto|nchw|nhwc
  bool debug = false;
};

class DrivableInfer {
 public:
  explicit DrivableInfer(const DrivableConfig& cfg);
  ~DrivableInfer();

  bool Init();
  bool Infer(const cv::Mat& bgr, cv::Mat* mask_u8, cv::Mat* overlay, cv::Mat* prob_out = nullptr);

  int input_w() const { return input_w_; }
  int input_h() const { return input_h_; }

 private:
  cv::Mat LetterboxBgr(const cv::Mat& bgr, LetterboxMeta* meta) const;
  bool PreprocessFeaturemap(const cv::Mat& bgr, cv::Mat* blob, LetterboxMeta* meta) const;

  bool Forward(const cv::Mat& blob);
  bool PostprocessBinary(const LetterboxMeta& meta, cv::Mat* mask_u8, cv::Mat* prob_out);

  cv::Mat ApplyPostFilters(const cv::Mat& prob);

  DrivableConfig cfg_;
  int input_h_ = 352;
  int input_w_ = 640;
  std::string input_layout_;
  std::string output_layout_;

  std::vector<cv::Mat> outputs_;
  cv::Mat prev_prob_;
  cv::Mat prev_mask_;

  // DNN context (Horizon BPU)
  void* ctx_ = nullptr;

  struct TensorInfo {
    int n = 1;
    int c = 1;
    int h = 0;
    int w = 0;
    int dtype = 0;
    std::string layout;
  };

  TensorInfo input_info_;
  std::vector<TensorInfo> output_infos_;

  std::vector<float> dfl_weights_;
  std::vector<std::vector<cv::Point2f>> grids_;
};
