// 独立进程仅替代 ROS 消息传输，直接编译原版单点建图函数与动力学因子。
#include "factors.h"
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace gtsam;
using namespace uavfactor;
using symbol_shorthand::X;
using symbol_shorthand::V;
using symbol_shorthand::U;

struct Odom_Data_t {
    Vector3 p, v;
    Eigen::Quaterniond q;
};
using Desired_State_t = Odom_Data_t;

struct buildJPCMFG {
    struct {
        struct {
            #include "parameters.inc"
        } factor_graph;
        struct { double x, y, z; } rt_drag;
        double mass;
    } param_;
    void buildFactorGraph(gtsam_fg&, gtsam_sols&, const std::vector<Desired_State_t>&,
                          const Odom_Data_t&, double);
};
#include "single_point.inc"

// 每次求解固定世界系法向残差。原版只有速度因子使用 vel_j，
// 因此将其减去 ΔF·dt/m 恰好在同一位置加入外力，并复用原版旋转雅可比。
class ResidualDynamics final : public DynamicsFactorTGyro {
    double delta_v_;
public:
    ResidualDynamics(const DynamicsFactorTGyro &base, double dv)
        : DynamicsFactorTGyro(base), delta_v_(dv) {}
    Vector evaluateError(const Pose3& pi, const Vector3& vi, const Vector4& u,
                         const Pose3& pj, const Vector3& vj, boost::optional<Matrix&> H1,
                         boost::optional<Matrix&> H2, boost::optional<Matrix&> H3,
                         boost::optional<Matrix&> H4, boost::optional<Matrix&> H5) const override {
        return DynamicsFactorTGyro::evaluateError(pi, vi, u, pj, vj - Vector3(0,delta_v_,0),
                                                   H1,H2,H3,H4,H5);
    }
};

void read_state(Odom_Data_t &state) {
    for (int j=0; j<3; ++j) std::cin >> state.p[j];
    for (int j=0; j<3; ++j) std::cin >> state.v[j];
    double w,x,y,z;
    if (!(std::cin >> w >> x >> y >> z)) throw std::runtime_error("状态输入不完整");
    state.q = Eigen::Quaterniond(w,x,y,z).normalized();
}

int main() try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout << std::setprecision(17);
    int horizon, wrap;
    double dt, mass, k, wall, onset, delta;
    while (std::cin >> horizon >> dt >> mass >> k >> wall >> onset >> wrap >> delta) {
        if (horizon < 1 || horizon > 200 || mass <= 0 || dt <= 0) return 2;
        buildJPCMFG builder;
        builder.param_.mass = mass;
        builder.param_.rt_drag = {-k, -wall, -onset};
        builder.param_.factor_graph.OPT_LENS_TRAJ = horizon;
        Odom_Data_t odom;
        read_state(odom);
        std::vector<Desired_State_t> des(horizon);
        for (auto &ref : des) read_state(ref);
        auto start = std::chrono::steady_clock::now();
        gtsam_fg graph;
        gtsam_sols initial;
        builder.buildFactorGraph(graph, initial, des, odom, dt);
        if (wrap) {
            int changed = 0;
            for (auto &factor : graph) {
                auto base = boost::dynamic_pointer_cast<DynamicsFactorTGyro>(factor);
                if (!base) continue;
                factor = boost::make_shared<ResidualDynamics>(*base, delta * float(dt) / mass);
                ++changed;
            }
            if (changed != horizon) throw std::runtime_error("动力学因子数量错误");
        }
        #include "lm.inc"
        LevenbergMarquardtOptimizer optimizer(graph, initial, parameters);
        auto result = optimizer.optimize();
        auto action = result.at<Vector4>(U(0));
        auto velocity = result.at<Vector3>(V(1));
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (!action.allFinite() || !velocity.allFinite()) throw std::runtime_error("求解结果非有限");
        std::cout << action.transpose() << " " << velocity.transpose() << " " << ms << " "
                  << optimizer.iterations() << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
