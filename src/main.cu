#include <opencv2/opencv.hpp>
#include <fstream>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;

// ================= CUDA KERNEL =================
__global__ void blurKernel(unsigned char* input,
                           unsigned char* output,
                           int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    int sum = 0;
    int count = 0;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = x + kx;
            int ny = y + ky;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                count++;
            }
        }
    }
    output[idx] = sum / count;
}

// ================= MAIN =================
int main()
{
    std::string inputDir = "data/input";
    std::string outputDir = "data/output";
    fs::create_directories(outputDir);

    std::vector<std::string> images;
    for (auto& p : fs::directory_iterator(inputDir)) {
        images.push_back(p.path().string());
    }

    if (images.empty()) {
        std::cerr << "No images found\n";
        return 1;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float totalTime = 0.0f;

    for (const auto& imgPath : images) {
        cv::Mat img = cv::imread(imgPath, cv::IMREAD_GRAYSCALE);
        if (img.empty()) continue;

        int width = img.cols;
        int height = img.rows;
        size_t size = width * height * sizeof(unsigned char);

        unsigned char *d_input, *d_output;
        cudaMalloc(&d_input, size);
        cudaMalloc(&d_output, size);

        cudaMemcpy(d_input, img.data, size, cudaMemcpyHostToDevice);

        dim3 threads(16, 16);
        dim3 blocks((width + threads.x - 1) / threads.x,
                    (height + threads.y - 1) / threads.y);

        cudaEventRecord(start);
        blurKernel<<<blocks, threads>>>(d_input, d_output, width, height);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        totalTime += ms;

        cv::Mat output(height, width, CV_8UC1);
        cudaMemcpy(output.data, d_output, size, cudaMemcpyDeviceToHost);

        std::string outPath = outputDir + "/" +
                              fs::path(imgPath).filename().string();
        cv::imwrite(outPath, output);

        cudaFree(d_input);
        cudaFree(d_output);
    }

    std::ofstream log("../logs/run_log.txt");
    log << "Processed " << images.size() << " images\n";
    log << "Total GPU kernel time (ms): " << totalTime << "\n";
    log.close();

    std::cout << "Processed " << images.size() << " images\n";
    std::cout << "Total GPU time: " << totalTime << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
