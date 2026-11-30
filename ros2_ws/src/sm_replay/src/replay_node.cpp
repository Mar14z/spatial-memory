#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include "rclcpp/rclcpp.hpp"
#include "sm_msgs/msg/observation.hpp"

namespace {

// 在整行里找 "key": 之后的位置，返回值的起点
const char* field(const std::string& line, const char* key) {
    const char* p = std::strstr(line.c_str(), key);
    return p ? p + std::strlen(key) : nullptr;
}

// 一行 JSON -> 一条 Observation
bool parse_line(const std::string& line, sm_msgs::msg::Observation& m) {
    const char* p = nullptr;
    if (!(p = field(line, "\"label\":"))) return false;
    m.label = static_cast<uint16_t>(std::atoi(p));
    if (!(p = field(line, "\"x\":"))) return false;
    m.pos[0] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"y\":"))) return false;
    m.pos[1] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"z\":"))) return false;
    m.pos[2] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"sx\":"))) return false;
    m.size[0] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"sy\":"))) return false;
    m.size[1] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"sz\":"))) return false;
    m.size[2] = std::strtof(p, nullptr);
    if (!(p = field(line, "\"ts\":"))) return false;
    m.ts_ns = std::strtoll(p, nullptr, 10);
    if (!(p = field(line, "\"conf\":"))) return false;
    m.confidence = std::strtof(p, nullptr);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("sm_replay");

    const std::string file = node->declare_parameter<std::string>("file", "");
    const double rate = node->declare_parameter<double>("rate", 2000.0);
    if (file.empty()) {
        RCLCPP_ERROR(node->get_logger(), "缺少参数 file");
        rclcpp::shutdown();
        return 2;
    }

    std::ifstream in(file);
    if (!in) {
        RCLCPP_ERROR(node->get_logger(), "打不开文件: %s", file.c_str());
        rclcpp::shutdown();
        return 1;
    }

    auto pub = node->create_publisher<sm_msgs::msg::Observation>(
        "/sm/observations", rclcpp::QoS(10).reliable());

    RCLCPP_INFO(node->get_logger(), "等待订阅者...");
    while (rclcpp::ok() && pub->get_subscription_count() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!rclcpp::ok()) return 0;
    RCLCPP_INFO(node->get_logger(), "订阅者已就绪，开始回放");

    const auto period = std::chrono::microseconds(
        static_cast<int64_t>(rate > 0.0 ? 1e6 / rate : 0));

    std::string line;
    uint64_t sent = 0, bad = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        sm_msgs::msg::Observation m;
        if (!parse_line(line, m)) {
            ++bad;
            continue;
        }
        pub->publish(m);
        ++sent;
        if (period.count() > 0) std::this_thread::sleep_for(period);
        if (!rclcpp::ok()) break;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    RCLCPP_INFO(node->get_logger(), "回放完成: sent=%llu bad=%llu %.1fms",
                static_cast<unsigned long long>(sent),
                static_cast<unsigned long long>(bad), ms);

    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    rclcpp::shutdown();
    return 0;
}