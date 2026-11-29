#include <chrono>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <cstdlib>
#include <string>
#include <cstring>
#include <cmath>
#include <limits>
#include <atomic>
#include <sys/stat.h>
// ROS 2 Includes
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64.hpp"
#include "rosgraph_msgs/msg/clock.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include <deque>
#include <algorithm>
// Gazebo Includes (libgz-transport13-*, libgz-msgs10-dev)
#include <gz/transport/Node.hh>
#include <gz/msgs/world_control.pb.h>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose_v.pb.h>
#include <gz/msgs/laserscan.pb.h>
// ZeroMQ Includes (requires cppzmq installed with libzmq3-dev)
#include <zmq.hpp> 

using namespace std::chrono_literals;

// Corresponds to Python struct.unpack('iI') (int32, uint32)
#pragma pack(push, 1)
struct ClockPayload {
    int32_t sec;
    uint32_t nanosec;
};

// Reply to the gym: clock + drone pose in the Gazebo world frame + the two arm lidars (range in metres, inf = no return)
// Python: struct.unpack('<iI9dI') = 84 bytes -> sec, nanosec, x, y, z, qx, qy, qz, qw, lidar_left, lidar_right, n_det
// followed by n_det DetectionRecords (12 doubles each)
struct StatePayload {
    int32_t sec;
    uint32_t nanosec;
    double px, py, pz;
    double qx, qy, qz, qw;
    double lidar_left, lidar_right;
    uint32_t n_det;
};
// One YOLO "person" detection plus the aircraft pose (Gazebo world frame) at the time the frame was captured
struct DetectionRecord {
    double stamp;       // simulation time of the frame [s]
    double az_deg;      // azimuth of the box centre, positive to the right of the optical axis
    double el_deg;      // elevation of the box centre, positive up
    double width_deg;   // horizontal angle subtended by the box
    double score;       // YOLO confidence 0..1
    double px, py, pz, qx, qy, qz, qw; // aircraft pose at `stamp`
};
#pragma pack(pop)

class ZMQBridge : public rclcpp::Node {
public:
    ZMQBridge() : Node("zmq_bridge_node"), context_(1), socket_(context_, zmq::socket_type::rep) {

        this->declare_parameter("step_size", 250); // How many multiples of the timestep in the world SDF (250Hz/4ms for PX4, 500Hz/2ms for ArduPilot)
        step_size_ = this->get_parameter("step_size").as_int();
        this->declare_parameter("physics_dt", 0.004); // Size of the physics timestep in seconds (4ms for PX4, 2ms for ArduPilot)
        physics_dt_ = this->get_parameter("physics_dt").as_double();
        RCLCPP_INFO(this->get_logger(), "Config: step size = %d, physics dt = %.4f", step_size_, physics_dt_);
        this->declare_parameter("init_duration", 80.0); // Duration to run unpaused during reset (seconds)
        init_duration_ = this->get_parameter("init_duration").as_double();
        
        // // 1. Option A: ZMQ TCP Setup (see self.ZMQ_TRANSPORT in aas_env.py)
        // socket_.bind("tcp://*:5555"); // '*' binds to all interfaces (equivalent to 0.0.0.0)
        // RCLCPP_INFO(this->get_logger(), "ZMQ REP socket bound to port 5555");

        // 1. Option B: ZMQ IPC Setup (see self.ZMQ_TRANSPORT in aas_env.py)
        const char* env_instance = std::getenv("INSTANCE");
        if (env_instance == nullptr) {
            RCLCPP_ERROR(this->get_logger(), "Environment variable 'INSTANCE' was not set.");
        }
        std::string instance_id = env_instance;
        std::string ipc_address = "ipc:///tmp/aas_zmq_sockets/bridge_inst" + instance_id + ".ipc";
        try {
            socket_.bind(ipc_address);
            std::string socket_path = ipc_address.substr(6); // Set permissions to 777 (anyone can read/write) so that aas_env can connect
            chmod(socket_path.c_str(), 0777);
            RCLCPP_INFO(this->get_logger(), "ZMQ REP socket bound to: %s", ipc_address.c_str());
        } catch (zmq::error_t& e) {
            RCLCPP_ERROR(this->get_logger(), "ZMQ Bind Error: %s", e.what());
        }

        // 2. ROS 2 Setup
        publisher_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/gym_cmd", 10); // [speed m/s, yaw ENU rad], consumed by px4_offboard's "gym-cmd" controller
        this->declare_parameter("detection_grace_ms", 300); // Wall-clock wait after each step for YOLO (asynchronous to the paused simulation) to publish
        detection_grace_ms_ = this->get_parameter("detection_grace_ms").as_int();
        this->declare_parameter("cmd_settle_ms", 50); // Wall-clock wait between publishing a command and stepping, so it reaches the aircraft container
        cmd_settle_ms_ = this->get_parameter("cmd_settle_ms").as_int();
        detections_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/detections", 10, std::bind(&ZMQBridge::detections_callback, this, std::placeholders::_1));
        
        subscription_ = this->create_subscription<rosgraph_msgs::msg::Clock>(
            "/clock", 10, 
            std::bind(&ZMQBridge::clock_callback, this, std::placeholders::_1));

        const char* env_world = std::getenv("WORLD");
        if (env_world == nullptr) {
            RCLCPP_ERROR(this->get_logger(), "Environment variable 'WORLD' was not set.");
        }
        std::string world_name = env_world;
        service_topic_ = "/world/" + world_name + "/control";
        world_name_ = world_name;

        // Pose of the aircraft (published by the SceneBroadcaster of every world)
        gz_node_.Subscribe("/world/" + world_name + "/pose/info", &ZMQBridge::pose_callback, this);

        // 3. Start ZMQ Thread
        running_ = true;
        zmq_thread_ = std::thread(&ZMQBridge::zmq_listener, this);
    }

    ~ZMQBridge() {
        running_ = false;
        clock_cv_.notify_all(); // Wake up the ZMQ thread if waiting for the clock
        if (zmq_thread_.joinable()) {
            zmq_thread_.join();
        }
        // Clean shutdown for ZMQ
        context_.close();
    }

private:
    zmq::context_t context_;
    zmq::socket_t socket_;
    
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr publisher_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
    int detection_grace_ms_ = 300;
    int cmd_settle_ms_ = 50;
    rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr subscription_;
    
    gz::transport::Node gz_node_;
    std::string service_topic_;

    std::thread zmq_thread_;
    std::atomic<bool> running_;

    // State received through gz-transport (callbacks run on gz threads)
    std::string world_name_;
    std::mutex state_mutex_;
    double px_ = 0, py_ = 0, pz_ = 0, qx_ = 0, qy_ = 0, qz_ = 0, qw_ = 0; // qw_ == 0 means "no pose received yet"
    double lidar_left_ = std::numeric_limits<double>::quiet_NaN();  // NaN means "no scan received yet"
    double lidar_right_ = std::numeric_limits<double>::quiet_NaN();
    bool left_subscribed_ = false, right_subscribed_ = false;
    struct PoseStamp { double t, px, py, pz, qx, qy, qz, qw; };
    std::deque<PoseStamp> pose_hist_;           // last ~5 s of simulated poses, to pair each detection with the pose at capture time
    std::vector<DetectionRecord> pending_dets_; // detections received since the last reply

    std::mutex clock_mutex_;
    std::condition_variable clock_cv_;
    bool clock_ready_ = false;
    ClockPayload current_clock_;
    double current_sim_time_ = 0.0;

    int step_size_;
    double physics_dt_;
    double init_duration_;

    void clock_callback(const rosgraph_msgs::msg::Clock::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(clock_mutex_);
        
        current_clock_.sec = msg->clock.sec;
        current_clock_.nanosec = msg->clock.nanosec;
        current_sim_time_ = msg->clock.sec + (msg->clock.nanosec * 1e-9);
        
        clock_ready_ = true;
        clock_cv_.notify_all(); // Notify waiting threads
    }

    void pose_callback(const gz::msgs::Pose_V &msg) {
        for (int i = 0; i < msg.pose_size(); ++i) {
            const auto &p = msg.pose(i);
            if (p.name().rfind("x500_", 0) == 0) { // top-level model named x500_<instance>
                std::lock_guard<std::mutex> lock(state_mutex_);
                px_ = p.position().x(); py_ = p.position().y(); pz_ = p.position().z();
                qx_ = p.orientation().x(); qy_ = p.orientation().y();
                qz_ = p.orientation().z(); qw_ = p.orientation().w();
                const double t = msg.header().stamp().sec() + msg.header().stamp().nsec() * 1e-9;
                pose_hist_.push_back({t, px_, py_, pz_, qx_, qy_, qz_, qw_});
                while (!pose_hist_.empty() && t - pose_hist_.front().t > 5.0) pose_hist_.pop_front();
                return;
            }
        }
    }

    static double first_range(const gz::msgs::LaserScan &msg) {
        return msg.ranges_size() > 0 ? static_cast<double>(msg.ranges(0)) : std::numeric_limits<double>::quiet_NaN();
    }
    void lidar_left_callback(const gz::msgs::LaserScan &msg) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        lidar_left_ = first_range(msg);
    }
    void lidar_right_callback(const gz::msgs::LaserScan &msg) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        lidar_right_ = first_range(msg);
    }

    // The sensors only exist once Gazebo has loaded the model, so look for their (scoped) topics until found
    void try_subscribe_lidars() {
        if (left_subscribed_ && right_subscribed_) return;
        std::vector<std::string> topics;
        gz_node_.TopicList(topics);
        const std::string prefix = "/world/" + world_name_ + "/model/x500_";
        auto ends_with = [](const std::string &s, const std::string &suffix) {
            return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        for (const auto &t : topics) {
            if (t.rfind(prefix, 0) != 0) continue;
            if (!left_subscribed_ && ends_with(t, "/sensor/lidar_left/scan")) {
                left_subscribed_ = gz_node_.Subscribe(t, &ZMQBridge::lidar_left_callback, this);
                RCLCPP_INFO(this->get_logger(), "Subscribed to %s", t.c_str());
            }
            if (!right_subscribed_ && ends_with(t, "/sensor/lidar_right/scan")) {
                right_subscribed_ = gz_node_.Subscribe(t, &ZMQBridge::lidar_right_callback, this);
                RCLCPP_INFO(this->get_logger(), "Subscribed to %s", t.c_str());
            }
        }
    }

    void detections_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
        const double t = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (pose_hist_.empty()) return;
        const PoseStamp *best = &pose_hist_.back(); // nearest pose in time, scanning from the newest
        double best_dt = std::abs(best->t - t);
        for (auto it = pose_hist_.rbegin(); it != pose_hist_.rend(); ++it) {
            const double dt = std::abs(it->t - t);
            if (dt < best_dt) { best_dt = dt; best = &(*it); }
            else if (it->t < t) break;
        }
        for (const auto &det : msg->detections) {
            if (det.results.empty()) continue;
            const auto &r = det.results.front();
            if (r.hypothesis.class_id != "person") continue;
            if (pending_dets_.size() >= 64) break;
            DetectionRecord rec{};
            rec.stamp = t;
            rec.az_deg = r.pose.pose.position.x; rec.el_deg = r.pose.pose.position.y; rec.width_deg = r.pose.pose.position.z;
            rec.score = r.hypothesis.score;
            rec.px = best->px; rec.py = best->py; rec.pz = best->pz;
            rec.qx = best->qx; rec.qy = best->qy; rec.qz = best->qz; rec.qw = best->qw;
            pending_dets_.push_back(rec);
        }
    }

    void set_gazebo_pause(bool pause) {
        gz::msgs::WorldControl req;
        req.set_pause(pause);
        gz::msgs::Boolean rep;
        bool result;
        gz_node_.Request(service_topic_, req, 1000, rep, result);
    }

    void step_gazebo() {
        gz::msgs::WorldControl req;
        req.set_pause(true);
        req.set_multi_step(static_cast<unsigned int>(step_size_));
        gz::msgs::Boolean rep;
        bool result;
        gz_node_.Request(service_topic_, req, 1000, rep, result);
    }

    void zmq_listener() {
        RCLCPP_INFO(this->get_logger(), "ZMQ listener thread started.");
        
        zmq::pollitem_t items[] = {
            { static_cast<void*>(socket_), 0, ZMQ_POLLIN, 0 }
        };

        while (rclcpp::ok() && running_) {
            zmq::poll(&items[0], 1, 100); // Poll with 100ms timeout to allow checking running_ flag
            try_subscribe_lidars();

            if (items[0].revents & ZMQ_POLLIN) {
                try {
                    // 1. Receive Action
                    zmq::message_t request;
                    auto res = socket_.recv(request, zmq::recv_flags::none);
                    if (!res) continue;
                    double action = *static_cast<double*>(request.data()); // Get action (double)
                    const double *req = static_cast<const double*>(request.data()); // Request: [mode (9999 = reset), speed m/s, yaw ENU rad]
                    const bool has_cmd = request.size() >= 3 * sizeof(double);
                    const double cmd_speed = has_cmd ? req[1] : 0.0;
                    const double cmd_yaw = has_cmd ? req[2] : 0.0;

                    bool received =  true; // Initialize and default to true
                    bool was_step = false;

                    // 2. Logic Dispatch
                    if (std::abs(action - 9999.0) < 0.001) { // RESET MODE
                        RCLCPP_INFO(this->get_logger(), "Received reset action (9999.0). Running unpaused...");

                        // A. Unpause simulation
                        double reset_start;
                        {
                            std::lock_guard<std::mutex> lock(clock_mutex_);
                            reset_start = current_sim_time_;
                        }
                        set_gazebo_pause(false);
                        // B. Wait loop
                        while (rclcpp::ok() && running_) {
                            std::unique_lock<std::mutex> lock(clock_mutex_);
                            if (clock_cv_.wait_for(lock, 200ms, [this, reset_start]{
                                return current_sim_time_ >= (reset_start + init_duration_);
                            })) {
                                break;
                            }
                        }
                        // C. Pause simulation
                        set_gazebo_pause(true);
                        RCLCPP_INFO(this->get_logger(), "Initialization Complete. Paused.");
                        {
                            std::lock_guard<std::mutex> lock(state_mutex_);
                            pending_dets_.clear();
                        }

                    } else { // STEP MODE
                        // A. Publish Action
                        was_step = true;
                        auto ros_msg = std_msgs::msg::Float64MultiArray();
                        ros_msg.data = {cmd_speed, cmd_yaw};
                        publisher_->publish(ros_msg);
                        std::this_thread::sleep_for(std::chrono::milliseconds(cmd_settle_ms_));
                        {
                            std::lock_guard<std::mutex> lock(state_mutex_);
                            pending_dets_.clear(); // Only keep detections from frames captured during this step
                        }
                        // B. Calculate Target Time
                        double target_time;
                        {
                            std::lock_guard<std::mutex> lock(clock_mutex_);
                            target_time = current_sim_time_ + (step_size_ * physics_dt_) - 0.0001;
                            clock_ready_ = false;
                        }
                        // C. Trigger Step
                        step_gazebo();
                        // D. Wait for Result
                        std::unique_lock<std::mutex> lock(clock_mutex_);
                        received = clock_cv_.wait_for(lock, 30000ms, [this, target_time]{
                            return current_sim_time_ >= target_time;
                        }); // Wait up to 30 seconds for clock_ready_ to become true
                    }

                    // 3. Send Reply
                    if (was_step && detection_grace_ms_ > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(detection_grace_ms_)); // Let YOLO publish the last frames of this step
                    }
                    StatePayload snapshot{};
                    std::vector<DetectionRecord> dets;
                    {
                        std::lock_guard<std::mutex> lock(clock_mutex_);
                        snapshot.sec = current_clock_.sec;
                        snapshot.nanosec = current_clock_.nanosec;
                    }
                    {
                        std::lock_guard<std::mutex> lock(state_mutex_);
                        snapshot.px = px_; snapshot.py = py_; snapshot.pz = pz_;
                        snapshot.qx = qx_; snapshot.qy = qy_; snapshot.qz = qz_; snapshot.qw = qw_;
                        snapshot.lidar_left = lidar_left_; snapshot.lidar_right = lidar_right_;
                        dets.swap(pending_dets_);
                        pending_dets_.clear();
                        std::sort(dets.begin(), dets.end(), [](const DetectionRecord &a, const DetectionRecord &b) { return a.score > b.score; });
                        if (dets.size() > 8) dets.resize(8);
                    }
                    if (!received) {
                        RCLCPP_WARN(this->get_logger(), "Update timeout!");
                        snapshot.sec = 0; snapshot.nanosec = 0;
                    }
                    if (!received) dets.clear();
                    snapshot.n_det = static_cast<uint32_t>(dets.size());
                    zmq::message_t reply(sizeof(StatePayload) + dets.size() * sizeof(DetectionRecord));
                    std::memcpy(reply.data(), &snapshot, sizeof(StatePayload));
                    if (!dets.empty()) {
                        std::memcpy(static_cast<char*>(reply.data()) + sizeof(StatePayload), dets.data(), dets.size() * sizeof(DetectionRecord));
                    }
                    socket_.send(reply, zmq::send_flags::none);

                } catch (const std::exception &e) {
                    RCLCPP_ERROR(this->get_logger(), "ZMQ Error: %s", e.what());
                }
            }
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ZMQBridge>());
    rclcpp::shutdown();
    return 0;
}
