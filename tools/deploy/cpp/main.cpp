#include "drivable_infer.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

static bool HasImageExt(const fs::path& p) {
  auto ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

static std::vector<fs::path> ListImages(const fs::path& src) {
  std::vector<fs::path> out;
  if (fs::is_regular_file(src)) {
    out.push_back(src);
    return out;
  }
  if (!fs::is_directory(src)) {
    return out;
  }
  for (auto& p : fs::recursive_directory_iterator(src)) {
    if (p.is_regular_file() && HasImageExt(p.path())) {
      out.push_back(p.path());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

static std::string GetArg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) {
      return argv[i + 1];
    }
  }
  return def;
}

int main(int argc, char** argv) {
  DrivableConfig cfg;
  cfg.model_path = GetArg(argc, argv, "--model", "");
  std::string src = GetArg(argc, argv, "--src", "");
  std::string out_dir = GetArg(argc, argv, "--out", "./deploy_out");
  cfg.input_layout = GetArg(argc, argv, "--input-layout", "auto");
  cfg.output_layout = GetArg(argc, argv, "--output-layout", "auto");
  cfg.score_thres = std::stof(GetArg(argc, argv, "--score-thres", "0.25"));
  cfg.nms_thres = std::stof(GetArg(argc, argv, "--nms-thres", "0.7"));
  cfg.mask_thres = std::stof(GetArg(argc, argv, "--mask-thres", "0.35"));
  cfg.mask_thres_low = std::stof(GetArg(argc, argv, "--mask-thres-low", "0.0"));
  cfg.temporal_alpha = std::stof(GetArg(argc, argv, "--temporal-alpha", "0.0"));
  cfg.min_area = std::stoi(GetArg(argc, argv, "--min-area", "0"));
  cfg.morph_kernel = std::stoi(GetArg(argc, argv, "--morph-kernel", "0"));

  if (cfg.model_path.empty() || src.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " --model /path/to/model.bin --src /path/to/images --out ./deploy_out\n";
    return 1;
  }

  DrivableInfer infer(cfg);
  if (!infer.Init()) {
    std::cerr << "Failed to init model: " << cfg.model_path << "\n";
    return 1;
  }

  fs::create_directories(out_dir);
  auto images = ListImages(fs::path(src));
  if (images.empty()) {
    std::cerr << "No images found: " << src << "\n";
    return 1;
  }

  for (const auto& p : images) {
    cv::Mat bgr = cv::imread(p.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
      continue;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    cv::Mat mask_u8, overlay;
    if (!infer.Infer(bgr, &mask_u8, &overlay, nullptr)) {
      std::cerr << "[warn] infer failed: " << p.filename().string() << "\n";
      continue;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string stem = p.stem().string();
    if (!mask_u8.empty()) {
      cv::imwrite((fs::path(out_dir) / (stem + "_mask.png")).string(), mask_u8);
    }
    if (!overlay.empty()) {
      cv::imwrite((fs::path(out_dir) / (stem + "_overlay.jpg")).string(), overlay);
    }
    if (!mask_u8.empty() && !overlay.empty()) {
      cv::Mat mask_vis;
      cv::cvtColor(mask_u8, mask_vis, cv::COLOR_GRAY2BGR);
      cv::Mat panel;
      cv::hconcat(std::vector<cv::Mat>{bgr, mask_vis, overlay}, panel);
      cv::imwrite((fs::path(out_dir) / (stem + "_panel.jpg")).string(), panel);
    }
    std::cout << "[ok] " << p.filename().string() << " time=" << ms << " ms\n";
  }
  return 0;
}
