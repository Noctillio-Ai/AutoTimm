"""Example: Deploy a TorchScript model in C++ (LibTorch) and mobile environments.

This example shows how to export an AutoTimm model with embedded self-describing
preprocessing metadata (readable via ``load_export_metadata()`` in Python or
LibTorch extra files in C++) and provides C++, CMake, Android, and iOS
integration templates.

Usage:
    python examples/deployment/deploy_torchscript_cpp.py
"""

from __future__ import annotations

import torch

from autotimm import (
    ImageClassifier,
    TransformConfig,
    export_to_torchscript,
    load_export_metadata,
)


def export_for_cpp():
    """Export an optimized TorchScript model with embedded metadata for C++."""
    print("=" * 70)
    print("Exporting Model for C++ (LibTorch) Deployment")
    print("=" * 70)

    # Attach TransformConfig so exact backbone normalization stats are embedded
    # inside the TorchScript archive (autotimm_metadata.json extra file).
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=1000,
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",  # Automatically unwrapped during export
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    ts_path = "model_for_cpp.pt"
    export_to_torchscript(
        model=model,
        save_path=ts_path,
        example_input=example_input,
        optimize=True,
    )

    metadata = load_export_metadata(ts_path)
    print(f"Exported: {ts_path}")
    print("Embedded metadata (use these exact stats in C++ preprocessing):")
    for key, value in metadata.items():
        print(f"  {key}: {value}")

    print("\nTip: You can also export a checkpoint from the CLI:")
    print(
        "  autotimm export-jit --checkpoint best.ckpt --output model_for_cpp.pt --input-size 224"
    )

    print("\n" + "=" * 70)
    print("C++ Deployment Code (LibTorch + OpenCV)")
    print("=" * 70)

    cpp_code = """
// File: inference.cpp
// Compile: g++ -std=c++17 inference.cpp -o inference \\
//          `pkg-config --cflags --libs opencv4` \\
//          -I${TORCH_PATH}/include \\
//          -L${TORCH_PATH}/lib -ltorch -ltorch_cpu -lc10

#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <unordered_map>
#include <vector>

class ImageClassifier {
public:
    explicit ImageClassifier(const std::string& model_path) {
        // Load model AND read embedded AutoTimm metadata extra file
        torch::jit::ExtraFilesMap extra_files = {{"autotimm_metadata.json", ""}};
        module_ = torch::jit::load(model_path, torch::kCPU, extra_files);
        module_.eval();
        std::cout << "Model loaded successfully\\n";
        if (!extra_files["autotimm_metadata.json"].empty()) {
            std::cout << "Metadata: " << extra_files["autotimm_metadata.json"] << "\\n";
        }
    }

    torch::Tensor preprocess(const cv::Mat& image) {
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(224, 224));
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

        // Match mean/std from embedded autotimm_metadata.json
        const std::vector<float> mean = {0.485f, 0.456f, 0.406f};
        const std::vector<float> std = {0.229f, 0.224f, 0.225f};

        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < resized.rows; ++i) {
                for (int j = 0; j < resized.cols; ++j) {
                    resized.at<cv::Vec3f>(i, j)[c] =
                        (resized.at<cv::Vec3f>(i, j)[c] - mean[c]) / std[c];
                }
            }
        }

        auto tensor = torch::from_blob(
            resized.data, {1, resized.rows, resized.cols, 3}, torch::kFloat32
        ).clone();
        return tensor.permute({0, 3, 1, 2}).contiguous();
    }

    std::pair<int, float> predict(const cv::Mat& image) {
        auto input_tensor = preprocess(image);
        torch::NoGradGuard no_grad;
        auto output = module_.forward({input_tensor}).toTensor();
        auto probabilities = torch::softmax(output, 1);
        auto [max_prob, max_idx] = probabilities.max(1);
        return {max_idx.item<int>(), max_prob.item<float>()};
    }

private:
    torch::jit::script::Module module_;
};

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <model.pt> <image.jpg>\\n";
        return 1;
    }

    ImageClassifier classifier(argv[1]);
    cv::Mat image = cv::imread(argv[2]);
    if (image.empty()) {
        std::cerr << "Error: Could not load image\\n";
        return 1;
    }

    auto [class_id, confidence] = classifier.predict(image);
    std::cout << "Predicted class: " << class_id
              << " (" << confidence * 100.0f << "%)\\n";
    return 0;
}
"""
    print(cpp_code)

    print("=" * 70)
    print("CMakeLists.txt Example")
    print("=" * 70)
    print(
        """
cmake_minimum_required(VERSION 3.18)
project(autotimm_inference)

set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(inference inference.cpp)
target_link_libraries(inference ${TORCH_LIBRARIES} ${OpenCV_LIBS})
"""
    )


def export_for_mobile():
    """Export a lightweight TorchScript model for mobile deployment."""
    print("\n" + "=" * 70)
    print("Exporting Lightweight Model for Mobile Deployment")
    print("=" * 70)

    model = ImageClassifier(
        backbone="mobilenetv3_small_100",
        num_classes=1000,
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    ts_path = "mobile_model.pt"
    export_to_torchscript(
        model=model,
        save_path=ts_path,
        example_input=example_input,
        optimize=True,
    )

    metadata = load_export_metadata(ts_path)
    print(f"Mobile model exported: {ts_path}")
    print(f"Embedded backbone:     {metadata.get('backbone')}")
    print(f"Embedded input_size:   {metadata.get('input_size')}")
    print("\nAndroid (PyTorch Mobile) & iOS (LibTorch / CoreML):")
    print("  - Load mobile_model.pt via org.pytorch.Module.load() (Android)")
    print("  - Or convert via ONNX/CoreML for Apple Neural Engine (iOS)")


def main():
    """Run C++ and mobile TorchScript deployment examples."""
    export_for_cpp()
    export_for_mobile()

    print("\n" + "=" * 70)
    print("See also:")
    print("  - docs/user-guide/deployment/cpp-deployment.md")
    print("  - docs/user-guide/deployment/mobile-deployment.md")
    print("=" * 70)


if __name__ == "__main__":
    main()
