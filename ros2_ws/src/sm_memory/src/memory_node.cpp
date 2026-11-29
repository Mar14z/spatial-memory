#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "sm/engine.hpp"
#include "sm_msgs/msg/observation.hpp"
#include "sm_msgs/srv/query_radius.hpp"

using sm_msgs::msg::Observation;

class MemoryNode : public rclcpp::Node {
public:
    MemoryNode() : Node("sm_memory") {
        const std::string db_path = declare_parameter<std::string>("db_path", "");
        sm::Config cfg;  // db_path 留空 = 纯内存模式
        cfg.db_path = db_path;
        
        engine_ = std::make_unique<sm::SpatialMemoryEngine>(cfg);

        sub_ = create_subscription<Observation>(
            "/sm/observations", rclcpp::QoS(10).reliable(),
            [this](const Observation::SharedPtr msg) { ingest(*msg); });

        timer_ = create_wall_timer(std::chrono::seconds(1), [this]() {
            const auto st = engine_->stats();
            RCLCPP_INFO(get_logger(),
                        "entities=%zu adds=%llu new=%llu updates=%llu features=%zu",
                        engine_->size(),
                        static_cast<unsigned long long>(st.adds),
                        static_cast<unsigned long long>(st.new_entities),
                        static_cast<unsigned long long>(st.updates),
                        engine_->feature_count());
        });

        // ==== 第 5 步新增：查询服务 ====
        srv_ = create_service<sm_msgs::srv::QueryRadius>(
            "/sm/query_radius",
            [this](const std::shared_ptr<sm_msgs::srv::QueryRadius::Request> req,
                   std::shared_ptr<sm_msgs::srv::QueryRadius::Response> res) {
                const float center[3] = {req->center[0], req->center[1], req->center[2]};
                const auto hits = engine_->query_radius(center, req->radius);
                res->results.reserve(hits.size());
                for (const auto& h : hits) {
                    sm_msgs::msg::QueryResult r;
                    r.id = h.id;
                    r.label = h.label;
                    for (int i = 0; i < 3; ++i) {
                        r.pos[i] = h.pos[i];
                        r.size[i] = h.size[i];
                    }
                    r.confidence = h.confidence;
                    r.last_seen_ns = h.last_seen_ns;
                    r.state = h.state;
                    res->results.push_back(r);
                }
                RCLCPP_INFO(get_logger(), "query_radius r=%.2f -> %zu hits",
                            req->radius, res->results.size());
            });
    }

private:
    void ingest(const Observation& msg) {
        sm::Observation o;
        o.label = msg.label;
        for (int i = 0; i < 3; ++i) {
            o.pos[i] = msg.pos[i];
            o.size[i] = msg.size[i];
        }
        o.confidence = msg.confidence;
        o.ts_ns = msg.ts_ns != 0 ? msg.ts_ns : now().nanoseconds();

        const uint64_t id = engine_->add_observation(o);
        if (!msg.feature.empty()) {
            engine_->set_feature(id, msg.feature.data(), msg.feature.size());
        }
    }

    std::unique_ptr<sm::SpatialMemoryEngine> engine_;
    rclcpp::Subscription<Observation>::SharedPtr sub_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Service<sm_msgs::srv::QueryRadius>::SharedPtr srv_;  // 新增
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MemoryNode>());
    rclcpp::shutdown();
    return 0;
}