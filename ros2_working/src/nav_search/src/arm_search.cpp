#include <chrono>
#include <memory>
#include <string>
#include <map>
#include <thread>
#include <future>
#include <cmath>
#include <mutex>
#include <algorithm>
#include <vector>
#include <array>
#include <random>
#include <numeric>
#include <limits>
#include <functional>

#include <sensor_msgs/msg/joint_state.hpp>
#include <interbotix_xs_msgs/msg/joint_single_command.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp/parameter_client.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Vector3.h>

#include "nav_search/action/detect_target.hpp"
#include "nav_search/action/scan_area.hpp"
#include "nav_search/srv/track_target.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"

#include <go2_interfaces/msg/web_rtc_req.hpp>

using namespace std::chrono_literals;

// Next-view planner and scan-coverage math. No ROS types, so it can be tested offline.
namespace nv {

struct Hyp { double x, y; };

struct CameraFov { double h_fov, v_fov; };   // rad, full angles

struct ScanLevel {
  double depression;   // rad, optical axis below horizontal
  double wrist;        // rad, wrist_angle command
  bool   zoom;
  int    waist_steps;
};

// Result of one planned move.
struct Move {
  double x = 0.0, y = 0.0, yaw = 0.0;
  double mean_range = 0.0, r_fin = 0.0, path_p = 0.0, travel = 0.0;
  bool   valid = false;        // a stop was found (feasible, or the least-violating fallback)
  bool   feasible = false;     // both chance constraints hold
  int    n_feasible = 0;       // feasible candidates found
  int    n_blocked = 0;        // candidates removed by the costmap
};

struct MoveParams {
  double r_clear;        // m, endpoint: P_pct distance to the hypotheses >= r_clear
  double path_clear;     // m, path: P_pct distance of the straight path >= R' = min(R, start P_pct)
  double pct;            // percentile p
  double grid_radius, grid_step;
  double max_travel;     // m, travel cap per move
  double det_range;      // m, fallback stops must be within this of the hypothesis median
  double z_quantile;     // one-sided quantile for the approach-line start, 1.645
  double line_step;      // m, approach-line outward step
};

// One horizontal bearing line: camera xy and unit horizontal direction.
struct BearingLine { double cx, cy, ex, ey; };

// Percentile with linear interpolation (numpy default). Sorts v.
inline double percentile(std::vector<double> &v, double p)
{
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double k = p / 100.0 * static_cast<double>(v.size() - 1);
  const size_t i = static_cast<size_t>(std::floor(k));
  const size_t j = std::min(i + 1, v.size() - 1);
  return v[i] + (k - static_cast<double>(i)) * (v[j] - v[i]);
}

inline double point_segment_dist(double ax, double ay, double bx, double by, double px, double py)
{
  const double vx = bx - ax, vy = by - ay;
  const double L2 = vx * vx + vy * vy;
  const double t = (L2 > 1e-12) ? std::clamp(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0) : 0.0;
  return std::hypot(ax + t * vx - px, ay + t * vy - py);
}

// Bearing-only information about point p from a view at c, added to I = [Ixx, Ixy, Iyy]:
// n n^T / (sigma^2 d^2), n the unit normal to the bearing.
inline void add_bearing_info(double cx, double cy, double px, double py, double inv_var, double I[3])
{
  const double dx = px - cx, dy = py - cy;
  const double d2 = dx * dx + dy * dy;
  if (d2 < 1e-6) return;
  const double k = inv_var / (d2 * d2);
  I[0] += k * dy * dy;
  I[1] -= k * dx * dy;
  I[2] += k * dx * dx;
}

// Standard deviation along unit direction (ux, uy) of the covariance I^-1.
inline double range_sigma(const double I[3], double ux, double uy, double cap)
{
  const double det = I[0] * I[2] - I[1] * I[1];
  if (det <= 1e-12) return cap;
  const double v = (ux * ux * I[2] - 2.0 * ux * uy * I[1] + uy * uy * I[0]) / det;
  return std::min(cap, std::sqrt(std::max(0.0, v)));
}

// View-1 hypotheses (protocol step 2). Sample target height z ~ U(0, min(h, z_max)) and elevation
// error eps ~ N(eps_mean, eps_sd);
// the true depression phi + eps gives horizontal distance d = (h - z)/tan(phi + eps) and slant
// range rho = (h - z)/sin(phi + eps). Keep samples whose implied size (box angle x rho) is in
// [w_min, w_max], weight by rho, resample, and place along the bearing with sideways jitter
// d * sigma_bearing. Returns the number of accepted samples before resampling.
inline int first_view_hypotheses(double cx, double cy, double h, double z_max, double bearing,
                                 double depression, double size_rad, double eps_mean, double eps_sd,
                                 double sigma_bearing, double w_min, double w_max, int n_out,
                                 std::mt19937 &rng, std::vector<Hyp> &out)
{
  std::uniform_real_distribution<double> unif_z(0.0, std::min(h, z_max));
  std::normal_distribution<double> eps(eps_mean, eps_sd);
  std::normal_distribution<double> unit(0.0, 1.0);

  std::vector<double> d, w;
  for (int i = 0; i < 20000; ++i) {
    const double z = unif_z(rng);
    const double a = depression + eps(rng);
    if (a < 0.5 * M_PI / 180.0) continue;
    const double rho = (h - z) / std::sin(a);
    const double size = size_rad * rho;
    if (size < w_min || size > w_max) continue;
    d.push_back((h - z) / std::tan(a));
    w.push_back(rho);
  }
  out.clear();
  const int accepted = static_cast<int>(d.size());
  if (accepted == 0) return 0;

  std::vector<double> cdf(w.size());
  std::partial_sum(w.begin(), w.end(), cdf.begin());
  const double step = cdf.back() / static_cast<double>(n_out);
  const double u0 = std::uniform_real_distribution<double>(0.0, step)(rng);
  const double ex = std::cos(bearing), ey = std::sin(bearing);
  size_t j = 0;
  for (int k = 0; k < n_out; ++k) {
    const double u = u0 + step * static_cast<double>(k);
    while (j + 1 < cdf.size() && cdf[j] < u) ++j;
    const double lat = unit(rng) * d[j] * sigma_bearing;
    out.push_back({cx + d[j] * ex - lat * ey, cy + d[j] * ey + lat * ex});
  }
  return accepted;
}

// Later-view hypotheses: samples of N(m, S), S = [Sxx, Sxy, Syy].
inline void gaussian_hypotheses(double mx, double my, const double S[3], int n,
                                std::mt19937 &rng, std::vector<Hyp> &out)
{
  std::normal_distribution<double> unit(0.0, 1.0);
  const double l11 = std::sqrt(std::max(S[0], 1e-12));
  const double l21 = S[1] / l11;
  const double l22 = std::sqrt(std::max(S[2] - l21 * l21, 1e-12));
  out.clear();
  for (int k = 0; k < n; ++k) {
    const double a = unit(rng), b = unit(rng);
    out.push_back({mx + l11 * a, my + l21 * a + l22 * b});
  }
}

// P_pct of the distances from x to the hypotheses, P_pct of the straight path x0 -> x, and the
// mean distance. dist/seg are scratch buffers of size N.
inline void move_stats(const std::vector<Hyp> &hyps, double x0, double y0, double x, double y,
                       double pct, std::vector<double> &dist, std::vector<double> &seg,
                       double &mean_range, double &r_fin, double &path_p)
{
  const size_t n = hyps.size();
  double sum = 0.0;
  for (size_t k = 0; k < n; ++k) {
    dist[k] = std::hypot(hyps[k].x - x, hyps[k].y - y);
    seg[k]  = point_segment_dist(x0, y0, x, y, hyps[k].x, hyps[k].y);
    sum += dist[k];
  }
  mean_range = sum / static_cast<double>(n);
  r_fin  = percentile(dist, pct);
  path_p = percentile(seg, pct);
}

// Path radius actually applied: R, or the robot's own P_pct distance if it already starts inside R.
inline double path_requirement(const std::vector<Hyp> &hyps, double x0, double y0, const MoveParams &P)
{
  std::vector<double> d0(hyps.size());
  for (size_t k = 0; k < hyps.size(); ++k) d0[k] = std::hypot(hyps[k].x - x0, hyps[k].y - y0);
  return std::min(P.path_clear, percentile(d0, P.pct));
}

// Move rule (protocol step 3): over a grid around the robot, minimise the mean distance to the
// hypotheses subject to P_pct{d_i} >= r_clear and P_pct{m_i} >= R'. Ties go to shorter travel.
// blocked(x, y) removes stops on obstacles. If nothing is feasible, return the least-violating
// unblocked stop within det_range of the hypothesis median (feasible = false).
template <class Blocked>
inline Move plan_move(const std::vector<Hyp> &hyps, double x0, double y0, const MoveParams &P,
                      Blocked blocked)
{
  Move best, fallback;
  const size_t n = hyps.size();
  if (n == 0) return best;

  std::vector<double> xs, ys;
  double mx = 0.0, my = 0.0;
  for (const auto &q : hyps) { xs.push_back(q.x); ys.push_back(q.y); mx += q.x; my += q.y; }
  mx /= static_cast<double>(n); my /= static_cast<double>(n);
  const double medx = percentile(xs, 50.0), medy = percentile(ys, 50.0);
  const double path_req = path_requirement(hyps, x0, y0, P);

  std::vector<double> dist(n), seg(n);
  double best_obj = std::numeric_limits<double>::infinity();
  double best_viol = -std::numeric_limits<double>::infinity();
  const double radius = std::min(P.grid_radius, P.max_travel);
  const int m = static_cast<int>(std::floor(radius / P.grid_step));
  for (int i = -m; i <= m; ++i) {
    for (int j = -m; j <= m; ++j) {
      const double ox = P.grid_step * i, oy = P.grid_step * j;
      const double travel = std::hypot(ox, oy);
      if (travel > radius) continue;
      const double x = x0 + ox, y = y0 + oy;
      if (blocked(x, y)) { ++best.n_blocked; continue; }

      double mean_range, r_fin, path_p;
      move_stats(hyps, x0, y0, x, y, P.pct, dist, seg, mean_range, r_fin, path_p);
      const Move cand{x, y, std::atan2(my - y, mx - x), mean_range, r_fin, path_p, travel,
                      true, false, 0, 0};

      if (r_fin >= P.r_clear && path_p >= path_req) {
        ++best.n_feasible;
        const double obj = mean_range + 1e-6 * travel;   // travel only breaks ties
        if (obj < best_obj) {
          best_obj = obj;
          const int nf = best.n_feasible, nb = best.n_blocked;
          best = cand; best.feasible = true; best.n_feasible = nf; best.n_blocked = nb;
        }
      } else if (std::hypot(x - medx, y - medy) <= P.det_range) {
        const double viol = std::min(r_fin - P.r_clear, path_p - path_req);
        if (viol > best_viol) { best_viol = viol; fallback = cand; }
      }
    }
  }
  if (best.feasible) return best;
  const int nb = best.n_blocked;
  fallback.feasible = false; fallback.n_feasible = 0; fallback.n_blocked = nb;
  return fallback;
}

// Approach-line search (protocol step 8): candidates x(D) = p - D v on the line from the robot to
// the estimate, starting at D0 = r_clear + z_quantile * sigma_r and stepping D outward until both
// sampled constraints hold and the stop is unblocked. Travel is capped at max_travel. Returns
// feasible = false if no D short of the robot's current distance works.
template <class Blocked>
inline Move plan_approach_line(const std::vector<Hyp> &hyps, double x0, double y0, double px, double py,
                               double sigma_r, const MoveParams &P, Blocked blocked)
{
  Move out;
  const size_t n = hyps.size();
  const double dx = px - x0, dy = py - y0;
  const double rho = std::hypot(dx, dy);
  if (n == 0 || rho < 1e-6) return out;
  const double vx = dx / rho, vy = dy / rho;
  const double path_req = path_requirement(hyps, x0, y0, P);

  std::vector<double> dist(n), seg(n);
  const double D0 = P.r_clear + P.z_quantile * sigma_r;
  for (double D = std::max(D0, rho - P.max_travel); D < rho; D += P.line_step) {
    const double x = px - D * vx, y = py - D * vy;
    if (blocked(x, y)) { ++out.n_blocked; continue; }
    double mean_range, r_fin, path_p;
    move_stats(hyps, x0, y0, x, y, P.pct, dist, seg, mean_range, r_fin, path_p);
    if (r_fin >= P.r_clear && path_p >= path_req) {
      const int nb = out.n_blocked;
      out = Move{x, y, std::atan2(vy, vx), mean_range, r_fin, path_p, std::hypot(x - x0, y - y0),
                 true, true, 1, nb};
      return out;
    }
  }
  return out;
}

// Weighted least-squares intersection of horizontal bearing lines (the midpoint for two), in two
// passes with w = 1/t^2, t the horizontal distance along each line. Rejects horizontal parallax
// below min_parallax, a point behind a camera, or a line missing the point by more than gap_tol.
inline bool triangulate_xy(const std::vector<BearingLine> &lines, double min_parallax, double gap_tol,
                           double p[2], double &gap_max, double &parallax)
{
  const size_t n = lines.size();
  gap_max = 0.0; parallax = 0.0;
  if (n < 2) return false;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const double c = std::clamp(lines[i].ex * lines[j].ex + lines[i].ey * lines[j].ey, -1.0, 1.0);
      parallax = std::max(parallax, std::acos(c));
    }
  }
  if (parallax < min_parallax) return false;

  std::vector<double> w(n, 1.0);
  for (int iter = 0; iter < 2; ++iter) {
    double A[3] = {0.0, 0.0, 0.0}, b[2] = {0.0, 0.0};   // A = [a00 a01; a01 a11]
    for (size_t i = 0; i < n; ++i) {
      const auto &L = lines[i];
      const double P00 = 1.0 - L.ex * L.ex, P01 = -L.ex * L.ey, P11 = 1.0 - L.ey * L.ey;
      A[0] += w[i] * P00; A[1] += w[i] * P01; A[2] += w[i] * P11;
      b[0] += w[i] * (P00 * L.cx + P01 * L.cy);
      b[1] += w[i] * (P01 * L.cx + P11 * L.cy);
    }
    const double det = A[0] * A[2] - A[1] * A[1];
    const double scale = 0.5 * (A[0] + A[2]);
    if (scale <= 0.0 || det < 1e-6 * scale * scale) return false;
    p[0] = ( A[2] * b[0] - A[1] * b[1]) / det;
    p[1] = (-A[1] * b[0] + A[0] * b[1]) / det;
    for (size_t i = 0; i < n; ++i) {
      const double t = (p[0] - lines[i].cx) * lines[i].ex + (p[1] - lines[i].cy) * lines[i].ey;
      if (t <= 0.0) return false;                      // behind the camera
      const double tc = std::max(t, 0.2);
      w[i] = 1.0 / (tc * tc);
    }
  }
  for (const auto &L : lines) {
    const double qx = p[0] - L.cx, qy = p[1] - L.cy;
    gap_max = std::max(gap_max, std::fabs(qx * L.ey - qy * L.ex));
  }
  return gap_max <= gap_tol;
}

// Wrist levels that leave no gap on the ground from the steepest level out to r_far.
// Depressions in rad; wrist maps 1:1 onto depression (wrist = w_ref + d - d_ref).
//   Level 0: full frame at d0.
//   Level 1: full frame, top edge at r_switch, but no further from level 0 than one VFOV less
//            the overlap.
//   Zoom:    from the full-frame top edge (plus overlap) out to r_far, seams overlapping by
//            `overlap`; at least min_zoom levels, spread evenly over the band.
// Waist steps per level: the narrowest horizontal cover of a frame is 2*atan(tan(H/2)*cos(V/2))
// (its top row when that row is level); step = that less the overlap.
inline std::vector<ScanLevel> plan_scan_levels(double d_ref, double w_ref, double d0, double h,
                                               double r_switch, double r_far,
                                               const CameraFov &full, const CameraFov &zoom,
                                               double overlap, int min_zoom, double span, int min_steps)
{
  auto steps_for = [&](const CameraFov &f) {
    const double step = 2.0 * std::atan(std::tan(0.5 * f.h_fov) * std::cos(0.5 * f.v_fov)) - overlap;
    const int n = static_cast<int>(std::ceil(span / step - 1e-9)) + 1;
    return std::max(min_steps, n);
  };
  auto level = [&](double d, bool z) {
    return ScanLevel{d, w_ref + (d - d_ref), z, steps_for(z ? zoom : full)};
  };

  std::vector<ScanLevel> levels;
  levels.push_back(level(d0, false));

  const double d_switch = std::atan2(h, r_switch);
  double d1 = d_switch - 0.5 * overlap + 0.5 * full.v_fov;
  d1 = std::max(d1, d0 - (full.v_fov - overlap));
  d1 = std::min(d1, d0);
  levels.push_back(level(d1, false));

  const double full_top = d1 - 0.5 * full.v_fov;
  const double a = full_top + overlap - 0.5 * zoom.v_fov;            // bottom edge on the full-frame seam
  const double b = std::atan2(h, r_far) + 0.5 * zoom.v_fov;          // top edge at r_far
  const int needed = (a <= b) ? 1
                   : static_cast<int>(std::ceil((a - b) / (zoom.v_fov - overlap) - 1e-9)) + 1;
  const int nz = std::max(needed, min_zoom);

  std::vector<double> dz;
  if (nz == 1) dz.push_back(0.5 * (a + b));
  else for (int k = 0; k < nz; ++k) dz.push_back(a + (b - a) * k / static_cast<double>(nz - 1));
  std::sort(dz.begin(), dz.end(), std::greater<double>());          // steep to shallow
  for (double d : dz) levels.push_back(level(d, true));
  return levels;
}

}  // namespace nv

enum class ScanState {
  FULL_SCAN,
  PLAN_VIEW,
  APPROACH_LINE,
  BASELINE_STEP,
  EVALUATE_DISTANCE,
  VELOCITY_APPROACH,
  LOCAL_RECOVERY,
  FINAL_INSPECTION,
  COMPLETE,
  ABORTED
};

// One viewing ray in the odom frame: camera origin c and unit direction u.
struct Ray {
  double c[3];
  double u[3];
  double h;          // camera height above the detection's ground plane
  double size_rad;   // longer box side / focal length (0 if unknown)
  int    seq;        // order of detection since acquisition
};

struct ScanContext {
  int    sweep_count = 0;
  int    max_sweeps_effective = 0;

  double target_x_odom = 0.0;
  double target_y_odom = 0.0;
  double target_z_odom = 0.0;   // triangulated height (0 for single-ray estimates)
  double current_distance_to_target = 0.0;

  std::vector<Ray> rays;        // rays from every detection since the last sweep hit

  bool   triangulated = false;  // target from the multi-ray solution (cov_xy valid)
  double cov_xy[3] = {0.0, 0.0, 0.0};   // horizontal covariance of the estimate (xx, xy, yy)
  int    planner_moves = 0;     // moves since acquisition or the last cap
  int    cap_hits = 0;          // times the move cap was reached
  double r0 = 0.0;              // ground-plane range at acquisition (logged only)

  int    next_seq = 0;
  bool   z_localised = false;   // height now from the localised rays only
  int    z_from_seq = -1;       // first ray with sigma_r <= sigma_need

  double x_base_last = 0.0;
  double y_base_last = 0.0;
};

class ArmSearchNode : public rclcpp::Node
{
public:
  using ScanArea       = nav_search::action::ScanArea;
  using ScanServer     = rclcpp_action::Server<ScanArea>;
  using ScanGoalHandle = rclcpp_action::ServerGoalHandle<ScanArea>;

  using DetectTarget   = nav_search::action::DetectTarget;
  using DetectClient   = rclcpp_action::Client<DetectTarget>;

  using TrackTarget = nav_search::srv::TrackTarget;
  using TrackClient = rclcpp::Client<TrackTarget>;

  using NavigateToPose = nav2_msgs::action::NavigateToPose;
  using Nav2Client     = rclcpp_action::Client<NavigateToPose>;

  ArmSearchNode()
  : Node("arm_search_tracking")
  {
    // --- Frames / joints ---
    planning_group_   = this->declare_parameter<std::string>("planning_group", "interbotix_arm");
    base_joint_name_  = this->declare_parameter<std::string>("base_joint_name", "waist");
    wrist_joint_name_ = this->declare_parameter<std::string>("wrist_joint_name", "wrist_angle");
    arm_base_frame_   = this->declare_parameter<std::string>("arm_base_frame", "vx300s/base_link");
    ee_link_          = this->declare_parameter<std::string>("ee_link", "vx300s/ee_gripper_link");
    cam_link_         = this->declare_parameter<std::string>("cam_link", "vx300s/camera_link");

    // --- Camera-circle geometry ---
    camera_height_        = this->declare_parameter<double>("camera_height",       0.5);
    radius_min_           = this->declare_parameter<double>("camera_radius_min",   0.20);
    radius_max_           = this->declare_parameter<double>("camera_radius_max",   0.3);
    radius_scale_factor_  = this->declare_parameter<double>("camera_radius_scale", 0.2);

    side_offset_       = this->declare_parameter<double>("side_offset", 0.31);
    yaw_tolerance_rad_ = this->declare_parameter<double>("yaw_tolerance_rad", 0.05);

    // --- Joint move polling ---
    joint_move_tolerance_ = this->declare_parameter<double>("joint_move_tolerance", 0.02);
    joint_move_timeout_   = this->declare_parameter<double>("joint_move_timeout", 3.0);
    joint_poll_rate_hz_   = this->declare_parameter<double>("joint_poll_rate_hz", 30.0);

    // --- FSM tunables ---
    max_sweeps_             = this->declare_parameter<int>("max_sweeps", 3);
    desired_final_distance_ = this->declare_parameter<double>("desired_final_distance", 0.38);
    nav2_switch_distance_   = this->declare_parameter<double>("nav2_switch_distance", 1.0);
    nav2_approach_margin_   = this->declare_parameter<double>("nav2_approach_margin", 0.30);
    // Plain cap on a single Nav2 step (triangulated range is not distance-limited).
    max_trusted_travel_     = this->declare_parameter<double>("max_trusted_travel", 3.0);

    local_recovery_waist_range_deg_ = this->declare_parameter<double>("local_recovery_waist_range_deg", 15.0);
    local_recovery_waist_steps_     = this->declare_parameter<int>("local_recovery_waist_steps", 5);
    local_recovery_wrist_delta_deg_ = this->declare_parameter<double>("local_recovery_wrist_delta_deg", 10.0);

    gps_gate_service_ = this->declare_parameter<std::string>("gps_gate_service", "set_gps_gate");

    // Stop the base rotation this many seconds' worth of travel early, so the
    // body's spin-down coast lands on target instead of overshooting it.
    rotation_stop_lead_s_ = this->declare_parameter<double>("rotation_stop_lead_s", 0.10);

    // --- Pub / sub ---
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/odom", 10,
      std::bind(&ArmSearchNode::odom_callback, this, std::placeholders::_1));

    cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(
      "/cmd_vel_out", 10);

    webrtc_pub_ = this->create_publisher<go2_interfaces::msg::WebRtcReq>("/webrtc_req", 10);

    // Hypothesis cloud and chosen stop at every planned move, for data collection.
    hyp_pub_  = this->create_publisher<sensor_msgs::msg::PointCloud2>("triangulation_hypotheses", 10);
    stop_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("triangulation_stop", 10);

    // Planned stops on cells at or above this cost are removed (OccupancyGrid scale: 1-98
    // inflation, 99 inscribed, 100 lethal). 1 = any inflated cell.
    costmap_block_cost_ = this->declare_parameter<int>("costmap_block_cost", 1);
    costmap_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/local_costmap/costmap", rclcpp::QoS(1).transient_local(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(costmap_mutex_);
        costmap_ = msg;
      });

    joint_single_pub_ = this->create_publisher<interbotix_xs_msgs::msg::JointSingleCommand>(
      "/vx300s/commands/joint_single", 10);

    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/vx300s/joint_states", 10,
      std::bind(&ArmSearchNode::joint_state_callback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(), "Planning group: %s", planning_group_.c_str());
    RCLCPP_INFO(get_logger(), "Arm base frame: %s", arm_base_frame_.c_str());
    RCLCPP_INFO(get_logger(), "EE link: %s / Camera link: %s", ee_link_.c_str(), cam_link_.c_str());

    // --- TF ---
    tf_buffer_   = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // --- ScanArea action server ---
    scan_server_ = rclcpp_action::create_server<ScanArea>(
      this, "scan_area",
      std::bind(&ArmSearchNode::handle_scan_goal,     this, std::placeholders::_1, std::placeholders::_2),
      std::bind(&ArmSearchNode::handle_scan_cancel,   this, std::placeholders::_1),
      std::bind(&ArmSearchNode::handle_scan_accepted, this, std::placeholders::_1));
  }

private:
  // === Lazy init helpers ====================================================

  void init_move_group_if_needed()
  {
    if (move_group_) return;

    RCLCPP_INFO(get_logger(), "Fetching robot_description, SRDF, and kinematics from /move_group...");

    auto param_node = rclcpp::Node::make_shared(
      "arm_search_param_client",
      rclcpp::NodeOptions().use_global_arguments(false));
    const std::string move_group_node_name = "/move_group";

    auto param_client = std::make_shared<rclcpp::AsyncParametersClient>(
      param_node, move_group_node_name);

    while (!param_client->wait_for_service(1s)) {
      if (!rclcpp::ok()) {
        RCLCPP_ERROR(get_logger(), "Interrupted waiting for %s param service.",
                     move_group_node_name.c_str());
        return;
      }
      RCLCPP_INFO(get_logger(), "Waiting for %s parameter service...",
                  move_group_node_name.c_str());
    }

    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(param_node);

    auto list_future = param_client->list_parameters({planning_group_}, 10);
    if (exec.spin_until_future_complete(list_future, 5s) != rclcpp::FutureReturnCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "Timed out listing kinematics parameters from %s",
                   move_group_node_name.c_str());
      exec.remove_node(param_node);
      return;
    }

    std::vector<std::string> names;
    for (const auto &n : list_future.get().names) {
      if (n.find("kinematics_solver") != std::string::npos) names.push_back(n);
    }
    RCLCPP_INFO(get_logger(), "Fetched %zu kinematics parameters", names.size());
    names.push_back("robot_description");
    names.push_back("robot_description_semantic");

    auto future = param_client->get_parameters(names);
    auto ret = exec.spin_until_future_complete(future, 5s);
    exec.remove_node(param_node);

    if (ret != rclcpp::FutureReturnCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "Timed out getting parameters from %s",
                   move_group_node_name.c_str());
      return;
    }

    auto params = future.get();
    const std::string group_prefix = planning_group_ + ".";
    std::vector<rclcpp::Parameter> valid;
    for (const auto &p : params) {
      if (p.get_type() == rclcpp::ParameterType::PARAMETER_NOT_SET) {
        RCLCPP_INFO(get_logger(), "Skipping unset parameter '%s'", p.get_name().c_str());
        continue;
      }
      std::string name = p.get_name();
      if (name.rfind(group_prefix, 0) == 0) {
        name = "robot_description_kinematics." + name;
      }
      rclcpp::Parameter q(name, p.get_parameter_value());
      if (!this->has_parameter(name)) {
        this->declare_parameter(name, q.get_parameter_value());
      }
      valid.push_back(q);
    }
    this->set_parameters(valid);

    RCLCPP_INFO(get_logger(), "Initializing MoveGroupInterface...");
    move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
      shared_from_this(), planning_group_);
    move_group_->setPlanningTime(3.0);

    RCLCPP_INFO(get_logger(), "MoveGroup planning frame: %s",
                move_group_->getPlanningFrame().c_str());
  }

  void init_detect_client_if_needed()
  {
    if (!detect_client_) {
      detect_client_ = rclcpp_action::create_client<DetectTarget>(
        shared_from_this(), "detect_target");
    }
  }

  void init_nav2_client_if_needed()
  {
    if (!nav2_client_) {
      nav2_client_ = rclcpp_action::create_client<NavigateToPose>(
        shared_from_this(), "navigate_to_pose");
    }
  }

  void init_track_client_if_needed()
  {
    if (!track_client_) {
      track_client_ = this->create_client<TrackTarget>("track_target");
    }
  }

  void init_gps_gate_client_if_needed()
  {
    if (!gps_gate_client_) {
      RCLCPP_INFO(get_logger(), "Creating GPS gate service client on '%s'...",
                  gps_gate_service_.c_str());
      gps_gate_client_ = this->create_client<std_srvs::srv::SetBool>(gps_gate_service_);
    }
  }

  // === GPS gate (map->odom freeze during a scan) ============================

  // pass_through = true  -> GPS flows to the global EKF (normal global nav)
  // pass_through = false -> GPS gated: map->odom held steady, motion odom-only
  bool call_gps_gate(bool pass_through)
  {
    init_gps_gate_client_if_needed();
    if (!gps_gate_client_) return false;

    if (!gps_gate_client_->wait_for_service(2s)) {
      RCLCPP_WARN(get_logger(),
                  "GPS gate service '%s' unavailable; leaving GPS fusion unchanged",
                  gps_gate_service_.c_str());
      return false;
    }

    auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
    request->data = pass_through;

    auto fut = gps_gate_client_->async_send_request(request);
    if (fut.wait_for(2s) != std::future_status::ready) {
      RCLCPP_WARN(get_logger(), "GPS gate service call timed out");
      return false;
    }

    auto res = fut.get();
    RCLCPP_INFO(get_logger(), "GPS gate -> %s",
                (res && res->success) ? "PASS-THROUGH" : "GATED");
    return true;
  }

  void cut_out_gps() { RCLCPP_INFO(get_logger(), "[GPS] cutting out GPS (freezing map->odom)"); call_gps_gate(false); }
  void restore_gps() { RCLCPP_INFO(get_logger(), "[GPS] restoring GPS fusion");                call_gps_gate(true);  }

  // RAII: restores GPS on ANY exit from execute_scan (success, abort, cancel,
  // early return, or a thrown exception).
  struct GpsGateGuard {
    ArmSearchNode* node;
    explicit GpsGateGuard(ArmSearchNode* n) : node(n) {}
    ~GpsGateGuard() { if (node) node->restore_gps(); }
    GpsGateGuard(const GpsGateGuard&) = delete;
    GpsGateGuard& operator=(const GpsGateGuard&) = delete;
  };

  // === ScanArea action callbacks ============================================

  rclcpp_action::GoalResponse handle_scan_goal(
    const rclcpp_action::GoalUUID &,
    std::shared_ptr<const ScanArea::Goal> goal)
  {
    RCLCPP_INFO(get_logger(),
                "Received ScanArea goal: angles [%.2f, %.2f], steps=%d, min_conf=%.2f",
                goal->start_angle, goal->end_angle, goal->num_steps, goal->min_confidence);
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  rclcpp_action::CancelResponse handle_scan_cancel(const std::shared_ptr<ScanGoalHandle>)
  {
    RCLCPP_INFO(get_logger(), "ScanArea goal cancel requested");
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  void handle_scan_accepted(const std::shared_ptr<ScanGoalHandle> goal_handle)
  {
    std::thread(&ArmSearchNode::execute_scan, this, goal_handle).detach();
  }

  // === Odometry cache (fresh yaw for base rotation) =========================

  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    odom_x_ = msg->pose.pose.position.x;
    odom_y_ = msg->pose.pose.position.y;
    odom_z_ = msg->pose.pose.position.z;
    const auto & q = msg->pose.pose.orientation;
    double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    odom_yaw_ = std::atan2(siny_cosp, cosy_cosp);
    have_odom_ = true;
  }

  bool get_robot_pose_odom_fast(double &x, double &y, double &yaw)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    if (!have_odom_) return false;
    x = odom_x_; y = odom_y_; yaw = odom_yaw_;
    return true;
  }

  // === TF helpers ===========================================================

  bool get_robot_pose_odom(double &x, double &y, double &yaw)
  {
    if (!tf_buffer_) return false;

    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform("odom", "base_link", tf2::TimePointZero);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Failed to get transform odom->base_link: %s", ex.what());
      return false;
    }

    x = tf.transform.translation.x;
    y = tf.transform.translation.y;
    const auto & q = tf.transform.rotation;
    double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    yaw = std::atan2(siny_cosp, cosy_cosp);
    return true;
  }

  bool transform_arm_point_to_odom(double xb, double yb, double &x_odom, double &y_odom)
  {
    if (!tf_buffer_) return false;

    geometry_msgs::msg::PoseStamped p_arm;
    p_arm.header.frame_id = detect_frame_;
    p_arm.header.stamp    = this->now();
    p_arm.pose.position.x = xb;
    p_arm.pose.position.y = yb;
    p_arm.pose.orientation.w = 1.0;

    try {
      auto p_odom = tf_buffer_->transform(p_arm, "odom", tf2::durationFromSec(0.5));
      x_odom = p_odom.pose.position.x;
      y_odom = p_odom.pose.position.y;
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Transform %s->odom failed: %s", detect_frame_.c_str(), ex.what());
      return false;
    }
  }

  bool transform_arm_point_to_base_link(double xb, double yb, double &x_bl, double &y_bl)
  {
    if (!tf_buffer_) return false;

    geometry_msgs::msg::PoseStamped p_arm;
    p_arm.header.frame_id = detect_frame_;
    p_arm.header.stamp    = this->now();
    p_arm.pose.position.x = xb;
    p_arm.pose.position.y = yb;
    p_arm.pose.orientation.w = 1.0;

    try {
      auto p_bl = tf_buffer_->transform(p_arm, "base_link", tf2::durationFromSec(0.5));
      x_bl = p_bl.pose.position.x;
      y_bl = p_bl.pose.position.y;
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Transform %s->base_link failed: %s", detect_frame_.c_str(), ex.what());
      return false;
    }
  }

  bool transform_odom_point_to_base_link(double xo, double yo, double zo, double &x_bl, double &y_bl)
  {
    if (!tf_buffer_) return false;
    try {
      auto T = tf_buffer_->lookupTransform("base_link", "odom", tf2::TimePointZero);
      tf2::Transform Tf;
      tf2::fromMsg(T.transform, Tf);
      tf2::Vector3 p = Tf * tf2::Vector3(xo, yo, zo);
      x_bl = p.x();
      y_bl = p.y();
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Transform odom->base_link failed: %s", ex.what());
      return false;
    }
  }

  // === Triangulation ========================================================

  // Viewing ray of the latest detection in odom: camera origin plus the pixel ray the YOLO node
  // returns (base_footprint, rotated into odom). Older results without a ray fall back to
  // camera -> ground point, which only exists for rays that descend. Call while the arm and base
  // are still at the detection pose.
  bool make_ray(double xb, double yb, Ray &ray)
  {
    if (!tf_buffer_) return false;
    try {
      auto T_fp  = tf_buffer_->lookupTransform("odom", detect_frame_, tf2::TimePointZero);
      auto T_cam = tf_buffer_->lookupTransform("odom", cam_link_, tf2::TimePointZero);
      tf2::Transform Tf;
      tf2::fromMsg(T_fp.transform, Tf);
      const tf2::Vector3 c(T_cam.transform.translation.x,
                           T_cam.transform.translation.y,
                           T_cam.transform.translation.z);
      tf2::Vector3 d;
      if (last_det_has_ray_) {
        d = Tf.getBasis() * tf2::Vector3(last_det_ray_[0], last_det_ray_[1], last_det_ray_[2]);
      } else {
        const tf2::Vector3 g = Tf * tf2::Vector3(xb, yb, 0.0);
        d = g - c;
        if (d.length() < 1e-3 || d.z() > -1e-3) return false;   // ground-point ray must descend
      }
      if (d.length() < 1e-6) return false;
      ray.h = c.z() - Tf.getOrigin().z();       // footprint is level and on the floor
      d.normalize();
      ray.c[0] = c.x(); ray.c[1] = c.y(); ray.c[2] = c.z();
      ray.u[0] = d.x(); ray.u[1] = d.y(); ray.u[2] = d.z();
      ray.size_rad = last_det_size_rad_;
      ray.seq = -1;
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "[Ray] TF lookup failed: %s", ex.what());
      return false;
    }
  }

  static double ray_depression(const Ray &r)
  {
    return std::atan2(-r.u[2], std::hypot(r.u[0], r.u[1]));
  }

  // Single-detection target point in odom. A ray that descends gives its ground point (z = 0);
  // a ray at or above the horizon has none, so use the point high_aim_range_ out along it.
  bool detection_point_odom(double xb, double yb, double &x, double &y, double &z)
  {
    if (!last_det_high_) {
      if (!std::isfinite(xb) || !std::isfinite(yb) || !transform_arm_point_to_odom(xb, yb, x, y)) {
        return false;
      }
      z = 0.0;
      return true;
    }
    Ray r;
    if (!make_ray(xb, yb, r)) return false;
    const double hn = std::hypot(r.u[0], r.u[1]);
    if (hn < 1e-6) return false;
    const double s = high_aim_range_ / hn;
    x = r.c[0] + r.u[0] * s;
    y = r.c[1] + r.u[1] * s;
    z = r.c[2] + r.u[2] * s;
    return true;
  }

  // Add the ray from a fresh detection and re-solve. Horizontal position from the rays' bearings
  // only (odometry has no z, so heights from different poses don't agree). Falls back to the
  // single-detection point when triangulation is not possible or is rejected.
  void update_target_from_detection(double xb, double yb, ScanContext &ctx)
  {
    Ray ray;
    if (make_ray(xb, yb, ray)) {
      ray.seq = ctx.next_seq++;
      ctx.rays.push_back(ray);
      if (ctx.rays.size() > max_rays_) ctx.rays.erase(ctx.rays.begin());
    }

    std::vector<nv::BearingLine> lines;
    for (const auto &r : ctx.rays) {
      const double hn = std::hypot(r.u[0], r.u[1]);
      if (hn > 1e-6) lines.push_back({r.c[0], r.c[1], r.u[0] / hn, r.u[1] / hn});
    }

    double p[2], gap = 0.0, parallax = 0.0;
    if (nv::triangulate_xy(lines, min_parallax_rad_, ray_gap_tol_, p, gap, parallax)) {
      ctx.target_x_odom = p[0];
      ctx.target_y_odom = p[1];
      update_covariance(ctx);
      update_height(ctx);
      RCLCPP_INFO(get_logger(),
        "[Triangulate] %zu rays: target (%.3f, %.3f) odom, z=%.3f (%s), parallax %.1f deg, "
        "max horizontal gap %.3f m, cov xx %.4f xy %.4f yy %.4f m^2",
        ctx.rays.size(), p[0], p[1], ctx.target_z_odom,
        ctx.z_localised ? "localised rays" : "all rays, aiming only",
        parallax * 180.0 / M_PI, gap, ctx.cov_xy[0], ctx.cov_xy[1], ctx.cov_xy[2]);
    } else {
      ctx.triangulated = false;
      double ox, oy, oz;
      if (detection_point_odom(xb, yb, ox, oy, oz)) {
        ctx.target_x_odom = ox;
        ctx.target_y_odom = oy;
        ctx.target_z_odom = oz;
      }
      RCLCPP_INFO(get_logger(),
        "[Triangulate] %zu rays, single-ray estimate (%.3f, %.3f, z=%.3f) odom%s "
        "(parallax %.1f deg, horizontal gap %.3f m)",
        ctx.rays.size(), ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom,
        last_det_high_ ? ", ray above horizon" : "", parallax * 180.0 / M_PI, gap);
    }
    last_known_x_odom_ = ctx.target_x_odom;
    last_known_y_odom_ = ctx.target_y_odom;
    last_known_z_odom_ = ctx.target_z_odom;
  }

  // Target height. Each ray's height where it passes the horizontal estimate; once a ray first
  // brings sigma_r to sigma_need or below, only that ray and later ones are averaged (these come
  // from close poses on about the same floor). Before that, all rays are averaged, for aiming only.
  void update_height(ScanContext &ctx)
  {
    double rx, ry, ryaw;
    if (!ctx.z_localised && ctx.triangulated && !ctx.rays.empty() &&
        get_robot_pose_odom(rx, ry, ryaw) && range_sigma_from(ctx, rx, ry) <= sigma_need_) {
      ctx.z_localised = true;
      ctx.z_from_seq = ctx.rays.back().seq;
      RCLCPP_INFO(get_logger(), "[Height] localised at ray %d; height from this ray on", ctx.z_from_seq);
    }

    double sum = 0.0;
    int n = 0;
    for (const auto &r : ctx.rays) {
      if (ctx.z_localised && r.seq < ctx.z_from_seq) continue;
      const double hn = std::hypot(r.u[0], r.u[1]);
      if (hn < 1e-6) continue;
      const double t = ((ctx.target_x_odom - r.c[0]) * r.u[0] + (ctx.target_y_odom - r.c[1]) * r.u[1]) / hn;
      if (t <= 0.0) continue;
      sum += r.c[2] + r.u[2] * t / hn;
      ++n;
    }
    if (n == 0) return;
    ctx.target_z_odom = sum / static_cast<double>(n);
    if (ctx.z_localised && (ctx.target_z_odom < min_target_z_ || ctx.target_z_odom > max_target_z_)) {
      RCLCPP_WARN(get_logger(), "[Height] z = %.3f m outside [%.2f, %.2f] m",
                  ctx.target_z_odom, min_target_z_, max_target_z_);
    }
  }

  // Horizontal covariance of the triangulated estimate from the bearings of all rays (2D
  // bearing-only information, the same model the planner uses).
  void update_covariance(ScanContext &ctx) const
  {
    double I[3] = {0.0, 0.0, 0.0};
    const double inv_var = 1.0 / (sigma_bearing_cov_ * sigma_bearing_cov_);
    for (const auto &r : ctx.rays) {
      nv::add_bearing_info(r.c[0], r.c[1], ctx.target_x_odom, ctx.target_y_odom, inv_var, I);
    }
    const double det = I[0] * I[2] - I[1] * I[1];
    ctx.triangulated = det > 1e-12;
    if (!ctx.triangulated) return;
    ctx.cov_xy[0] =  I[2] / det;
    ctx.cov_xy[1] = -I[1] / det;
    ctx.cov_xy[2] =  I[0] / det;
  }

  // Range standard deviation of the estimate as seen from (rx, ry).
  static double range_sigma_from(const ScanContext &ctx, double rx, double ry)
  {
    const double dx = ctx.target_x_odom - rx, dy = ctx.target_y_odom - ry;
    const double r = std::hypot(dx, dy);
    if (r < 1e-6) return 0.0;
    const double ux = dx / r, uy = dy / r;
    const double v = ux * ux * ctx.cov_xy[0] + 2.0 * ux * uy * ctx.cov_xy[1] + uy * uy * ctx.cov_xy[2];
    return std::sqrt(std::max(0.0, v));
  }

  // === Next-view planning ===================================================

  // Hypotheses for the planner: N(p, cov) once triangulated (protocol step 6), otherwise the view-1
  // model from the latest ray (step 2). False if the view-1 cloud is empty.
  bool build_hypotheses(const ScanContext &ctx)
  {
    if (ctx.triangulated) {
      nv::gaussian_hypotheses(ctx.target_x_odom, ctx.target_y_odom, ctx.cov_xy,
                              n_hypotheses_, rng_, hyps_);
      RCLCPP_INFO(get_logger(),
        "[Hypotheses] N((%.3f, %.3f), [%.4f %.4f; %.4f %.4f]) from %zu rays",
        ctx.target_x_odom, ctx.target_y_odom, ctx.cov_xy[0], ctx.cov_xy[1], ctx.cov_xy[1],
        ctx.cov_xy[2], ctx.rays.size());
      return true;
    }
    if (ctx.rays.empty()) return false;

    const Ray &r = ctx.rays.back();
    const double bearing    = std::atan2(r.u[1], r.u[0]);
    const double depression = ray_depression(r);
    int accepted = nv::first_view_hypotheses(r.c[0], r.c[1], r.h, r.h, bearing, depression, r.size_rad,
                                             eps_mean_, eps_sd_, sigma_bearing_, size_min_, size_max_,
                                             n_hypotheses_, rng_, hyps_);
    bool fallback = false;
    if (accepted < min_accepted_) {
      // No size check: cap the height so draws near the camera don't put hypotheses beside the robot.
      RCLCPP_WARN(get_logger(),
        "[Hypotheses] size window kept %d draws (box %.4f rad); redrawing with z <= %.2f m, no size check",
        accepted, r.size_rad, z_cap_);
      accepted = nv::first_view_hypotheses(r.c[0], r.c[1], r.h, z_cap_, bearing, depression, r.size_rad,
                                           eps_mean_, eps_sd_, sigma_bearing_,
                                           0.0, std::numeric_limits<double>::infinity(),
                                           n_hypotheses_, rng_, hyps_);
      fallback = true;
    }
    if (hyps_.empty()) return false;

    std::vector<double> d;
    for (const auto &q : hyps_) d.push_back(std::hypot(q.x - r.c[0], q.y - r.c[1]));
    const double p5 = nv::percentile(d, 5.0), p50 = nv::percentile(d, 50.0), p95 = nv::percentile(d, 95.0);
    RCLCPP_INFO(get_logger(),
      "[Hypotheses] view 1: cam (%.3f, %.3f) h %.3f m, bearing %.2f deg, depression %.2f deg, "
      "box %.4f rad, ground-plane range %.2f m; accepted %d%s; range P5/P50/P95 %.2f/%.2f/%.2f m",
      r.c[0], r.c[1], r.h, bearing * 180.0 / M_PI, depression * 180.0 / M_PI, r.size_rad,
      r.h / std::tan(std::max(depression, 1e-3)), accepted, fallback ? " (z-cap fallback)" : "",
      p5, p50, p95);
    return true;
  }

  // Hypothesis cloud as PointCloud2 (odom): x, y, z = 0, and the move index so a bag can be
  // split by move.
  void publish_hypotheses(int move)
  {
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = "odom";
    msg.header.stamp = this->now();
    sensor_msgs::PointCloud2Modifier mod(msg);
    mod.setPointCloud2Fields(4,
      "x", 1, sensor_msgs::msg::PointField::FLOAT32,
      "y", 1, sensor_msgs::msg::PointField::FLOAT32,
      "z", 1, sensor_msgs::msg::PointField::FLOAT32,
      "move", 1, sensor_msgs::msg::PointField::UINT32);
    mod.resize(hyps_.size());
    sensor_msgs::PointCloud2Iterator<float> ix(msg, "x"), iy(msg, "y"), iz(msg, "z");
    sensor_msgs::PointCloud2Iterator<uint32_t> im(msg, "move");
    for (const auto &q : hyps_) {
      *ix = static_cast<float>(q.x); *iy = static_cast<float>(q.y); *iz = 0.0f;
      *im = static_cast<uint32_t>(move);
      ++ix; ++iy; ++iz; ++im;
    }
    hyp_pub_->publish(msg);
  }

  void publish_stop(double x, double y, double yaw)
  {
    geometry_msgs::msg::PoseStamped msg;
    msg.header.frame_id = "odom";
    msg.header.stamp = this->now();
    msg.pose.position.x = x;
    msg.pose.position.y = y;
    msg.pose.orientation.z = std::sin(0.5 * yaw);
    msg.pose.orientation.w = std::cos(0.5 * yaw);
    stop_pub_->publish(msg);
  }

  // Costmap check for planned stops: true if the local costmap cell under (x, y) [odom] has cost
  // >= costmap_block_cost_. Cells outside the costmap, and unknown cells, are not blocked.
  std::function<bool(double, double)> make_blocked_check()
  {
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr grid;
    {
      std::lock_guard<std::mutex> lock(costmap_mutex_);
      grid = costmap_;
    }
    if (!grid) {
      RCLCPP_WARN(get_logger(), "[Costmap] no local costmap received; stops not checked");
      return [](double, double) { return false; };
    }
    tf2::Transform T;
    try {
      auto tf = tf_buffer_->lookupTransform(grid->header.frame_id, "odom", tf2::TimePointZero);
      tf2::fromMsg(tf.transform, T);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "[Costmap] odom->%s failed: %s; stops not checked",
                  grid->header.frame_id.c_str(), ex.what());
      return [](double, double) { return false; };
    }
    const int threshold = costmap_block_cost_;
    return [grid, T, threshold](double x, double y) {
      const tf2::Vector3 q = T * tf2::Vector3(x, y, 0.0);
      const auto &info = grid->info;
      const int i = static_cast<int>(std::floor((q.x() - info.origin.position.x) / info.resolution));
      const int j = static_cast<int>(std::floor((q.y() - info.origin.position.y) / info.resolution));
      if (i < 0 || j < 0 || i >= static_cast<int>(info.width) || j >= static_cast<int>(info.height)) {
        return false;
      }
      return grid->data[static_cast<size_t>(j) * info.width + static_cast<size_t>(i)] >= threshold;
    };
  }

  // Full frame near the robot, center crop beyond zoom_range_. Only for detections taken after
  // the arm has been aimed at the estimate, so the target is near the image centre.
  std::string detect_mode_for(double x_odom, double y_odom)
  {
    if (!use_zoom_) return "move";
    double rx, ry, ryaw;
    if (!get_robot_pose_odom(rx, ry, ryaw)) return "move";
    return (std::hypot(x_odom - rx, y_odom - ry) > zoom_range_) ? "move_zoom" : "move";
  }

  // === Scan coverage ========================================================

  // Optical-axis depression and camera height, both relative to the level footprint.
  bool get_camera_depression(double &depression, double &height)
  {
    try {
      auto T = tf_buffer_->lookupTransform(detect_frame_, cam_link_, tf2::TimePointZero);
      tf2::Quaternion q;
      tf2::fromMsg(T.transform.rotation, q);
      double roll, pitch, yaw;
      tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
      depression = pitch;
      height = T.transform.translation.z;
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "[Scan] camera TF lookup failed: %s", ex.what());
      return false;
    }
  }

  // Wrist levels for the sweep, from the camera depression measured at the Search pose.
  // Level 0 is the previous scan's steepest level; the rest come from nv::plan_scan_levels.
  std::vector<nv::ScanLevel> plan_scan_levels(double span, int min_steps)
  {
    const double deg = M_PI / 180.0;
    double w_ref, d_ref, h;
    if (get_joint_position(wrist_joint_name_, w_ref) && get_camera_depression(d_ref, h)) {
      const double w0 = search_wrist_angle_ + 20.0 * deg;
      // Without zoom the far levels are full frame too, and one is enough if it covers the band.
      auto levels = nv::plan_scan_levels(d_ref, w_ref, d_ref + (w0 - w_ref), h,
                                         zoom_range_, scan_far_range_, fov_full_,
                                         use_zoom_ ? fov_zoom_ : fov_full_, fov_overlap_,
                                         use_zoom_ ? min_zoom_levels_ : 1, span, min_steps);
      if (!use_zoom_) for (auto &L : levels) L.zoom = false;
      RCLCPP_INFO(get_logger(), "[Scan] Search pose: wrist %.3f rad, axis %.1f deg down, camera %.3f m",
                  w_ref, d_ref / deg, h);
      for (size_t k = 0; k < levels.size(); ++k) {
        auto &L = levels[k];
        const double clamped = std::clamp(L.wrist, wrist_min_, wrist_max_);
        if (clamped != L.wrist) {
          RCLCPP_WARN(get_logger(), "[Scan] level %zu wrist %.3f rad outside limits; clamped to %.3f",
                      k, L.wrist, clamped);
          L.depression += clamped - L.wrist;
          L.wrist = clamped;
        }
        const double v = L.zoom ? fov_zoom_.v_fov : fov_full_.v_fov;
        const double top = L.depression - 0.5 * v, bottom = L.depression + 0.5 * v;
        RCLCPP_INFO(get_logger(),
          "[Scan] level %zu %s: wrist %.3f rad, axis %.1f deg, edges %.1f-%.1f deg "
          "(ground %.2f-%.2f m), %d waist steps",
          k, L.zoom ? "zoom" : "full", L.wrist, L.depression / deg, top / deg, bottom / deg,
          bottom < 0.5 * M_PI ? h / std::tan(bottom) : 0.0,
          top > 1e-3 ? h / std::tan(top) : std::numeric_limits<double>::infinity(), L.waist_steps);
      }
      return levels;
    }

    RCLCPP_WARN(get_logger(), "[Scan] no wrist/camera state; using fixed wrist offsets");
    const double offsets[4] = { +20.0 * deg, 0.0, -20.0 * deg, -26.0 * deg };
    std::vector<nv::ScanLevel> levels;
    for (int k = 0; k < 4; ++k) {
      const bool zoom = use_zoom_ && k >= 2;
      levels.push_back({0.0, search_wrist_angle_ + offsets[k], zoom, zoom ? 2 * min_steps : min_steps});
    }
    return levels;
  }

  // === Camera-circle pose computation =======================================

  geometry_msgs::msg::Pose compute_camera_pose_on_circle(const geometry_msgs::msg::Point &target_arm,double height)
  {
    double X = target_arm.x, Y = target_arm.y, Z = target_arm.z;

    double r_xy = std::sqrt(X*X + Y*Y);
    if (r_xy < 1e-3) r_xy = 1e-3;

    double ux = X / r_xy, uy = Y / r_xy;

    double R_des = radius_scale_factor_ * r_xy;
    R_des = std::clamp(R_des, radius_min_, radius_max_);

    geometry_msgs::msg::Pose cam_pose;
    cam_pose.position.x = ux * R_des;
    cam_pose.position.y = uy * R_des;
    cam_pose.position.z = height;

    tf2::Vector3 cam_pos(cam_pose.position.x, cam_pose.position.y, cam_pose.position.z);
    tf2::Vector3 tgt_pos(X, Y, Z);

    tf2::Vector3 x_axis = tgt_pos - cam_pos;
    if (x_axis.length2() < 1e-6) x_axis = tf2::Vector3(1.0, 0.0, 0.0);
    x_axis.normalize();

    tf2::Vector3 world_up(0.0, 0.0, 1.0);
    tf2::Vector3 y_axis = x_axis.cross(-world_up);
    tf2::Vector3 z_axis = x_axis.cross(y_axis);

    if (y_axis.length2() < 1e-6) {
      z_axis = tf2::Vector3(0.0, 0.0, 1.0);
      y_axis = tf2::Vector3(0.0, 1.0, 0.0);
      x_axis = tf2::Vector3(1.0, 0.0, 0.0);
    }
    y_axis.normalize();
    z_axis.normalize();

    tf2::Matrix3x3 R(
      x_axis.x(), y_axis.x(), z_axis.x(),
      x_axis.y(), y_axis.y(), z_axis.y(),
      x_axis.z(), y_axis.z(), z_axis.z());

    tf2::Quaternion q;
    R.getRotation(q);
    q.normalize();
    cam_pose.orientation = tf2::toMsg(q);

    geometry_msgs::msg::Pose ee_pose;
    if (!cameraPoseToEePoseInBase(cam_pose, ee_pose)) {
      return cam_pose;
    }
    return ee_pose;
  }

  bool cameraPoseToEePoseInBase(const geometry_msgs::msg::Pose& cam_pose_in_base,
                                geometry_msgs::msg::Pose& ee_pose_in_base)
  {
    geometry_msgs::msg::TransformStamped ee_to_cam;
    try {
      ee_to_cam = tf_buffer_->lookupTransform(ee_link_, cam_link_, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN(get_logger(), "TF lookup %s->%s failed: %s",
                  ee_link_.c_str(), cam_link_.c_str(), ex.what());
      return false;
    }

    tf2::Transform T_base_cam, T_ee_cam;
    tf2::fromMsg(cam_pose_in_base, T_base_cam);
    tf2::fromMsg(ee_to_cam.transform, T_ee_cam);

    tf2::Transform T_base_ee = T_base_cam * T_ee_cam.inverse();

    ee_pose_in_base.position.x = T_base_ee.getOrigin().x();
    ee_pose_in_base.position.y = T_base_ee.getOrigin().y();
    ee_pose_in_base.position.z = T_base_ee.getOrigin().z();
    ee_pose_in_base.orientation = tf2::toMsg(T_base_ee.getRotation());

    double roll, pitch, yaw;
    tf2::Matrix3x3(T_base_ee.getRotation()).getRPY(roll, pitch, yaw);
    return true;
  }

  bool move_arm_to_pose(const geometry_msgs::msg::Pose &pose)
  {
    if (!move_group_) return false;

    move_group_->setStartStateToCurrentState();
    move_group_->setPoseTarget(pose, ee_link_);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (move_group_->plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "No plan found for camera tracking pose");
      return false;
    }
    if (move_group_->execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "Execution for camera tracking pose failed");
      return false;
    }
    return true;
  }

  // === Joint state tracking / single-joint moves ============================

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(joint_state_mutex_);
    for (size_t i = 0; i < msg->name.size(); ++i) {
      latest_joint_positions_[msg->name[i]] = msg->position[i];
    }
  }

  bool get_joint_position(const std::string &joint_name, double &position)
  {
    std::lock_guard<std::mutex> lock(joint_state_mutex_);
    auto it = latest_joint_positions_.find(joint_name);
    if (it == latest_joint_positions_.end()) return false;
    position = it->second;
    return true;
  }

  bool move_single_joint_fast(const std::string &joint_name, double target_angle)
  {
    if (!joint_single_pub_) {
      RCLCPP_ERROR(get_logger(), "joint_single_pub_ not initialized");
      return false;
    }

    double start_pos = 0.0;
    if (!get_joint_position(joint_name, start_pos)) {
      RCLCPP_WARN(get_logger(),
                  "No joint_states yet for '%s'; publishing command anyway", joint_name.c_str());
    }

    interbotix_xs_msgs::msg::JointSingleCommand cmd;
    cmd.name = joint_name;
    cmd.cmd  = target_angle;
    joint_single_pub_->publish(cmd);

    rclcpp::Rate rate(joint_poll_rate_hz_);
    auto start_time = this->now();
    int consecutive_ok = 0;

    while (rclcpp::ok()) {
      double elapsed = (this->now() - start_time).seconds();
      if (elapsed > joint_move_timeout_) {
        RCLCPP_WARN(get_logger(), "Timeout waiting for joint '%s' -> %.3f rad (%.2fs)",
                    joint_name.c_str(), target_angle, elapsed);
        return false;
      }

      double current_pos;
      if (get_joint_position(joint_name, current_pos)) {
        if (std::fabs(current_pos - target_angle) < joint_move_tolerance_) {
          if (++consecutive_ok >= 2) return true;
        } else {
          consecutive_ok = 0;
        }
      }
      rate.sleep();
    }
    return false;
  }

  bool move_base_to(double target_angle)  { return move_single_joint_fast(base_joint_name_, target_angle); }
  bool move_wrist_to(double target_angle) { return move_single_joint_fast(wrist_joint_name_, target_angle); }

  // === Full-arm joint state capture / restore ===============================

  std::map<std::string, double> capture_arm_joint_state()
  {
    std::map<std::string, double> state;
    if (!move_group_) return state;

    move_group_->setStartStateToCurrentState();
    std::vector<std::string> names  = move_group_->getJointNames();
    std::vector<double>      values = move_group_->getCurrentJointValues();
    for (size_t i = 0; i < names.size() && i < values.size(); ++i) {
      state[names[i]] = values[i];
    }
    return state;
  }

  bool restore_arm_joint_state(const std::map<std::string, double> &saved_state)
  {
    if (!move_group_ || saved_state.empty()) return false;

    move_group_->setStartStateToCurrentState();
    if (!move_group_->setJointValueTarget(saved_state)) {
      RCLCPP_ERROR(get_logger(), "Failed to set joint value target for state restore");
      return false;
    }

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (move_group_->plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "No plan found to restore joint state");
      return false;
    }
    if (move_group_->execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "Execution to restore joint state failed");
      return false;
    }
    return true;
  }

  // Track once, target given in ODOM: odom -> arm_base -> circle pose -> MoveIt
  bool track_target_once(double target_x_odom, double target_y_odom, double target_z_odom = 0.0)
  {
    if (!tf_buffer_) return false;

    geometry_msgs::msg::PoseStamped tgt_odom;
    tgt_odom.header.frame_id = "odom";
    tgt_odom.header.stamp    = this->now();
    tgt_odom.pose.position.x = target_x_odom;
    tgt_odom.pose.position.y = target_y_odom;
    tgt_odom.pose.position.z = target_z_odom;
    tgt_odom.pose.orientation.w = 1.0;

    geometry_msgs::msg::PoseStamped tgt_arm;
    try {
      tgt_arm = tf_buffer_->transform(tgt_odom, arm_base_frame_, tf2::durationFromSec(0.5));
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Transform odom->%s failed: %s", arm_base_frame_.c_str(), ex.what());
      return false;
    }

        if (!move_group_) return false;

    for (int i = 0; ; ++i) {
      const double h = camera_height_ - track_height_step_ * static_cast<double>(i);
      if (i > 0 && h < track_height_floor_ - 1e-6) break;

      geometry_msgs::msg::Pose ee_pose = compute_camera_pose_on_circle(tgt_arm.pose.position, h);

      move_group_->setStartStateToCurrentState();
      move_group_->setJointValueTarget(move_group_->getCurrentJointValues());
      if (!move_group_->setJointValueTarget(ee_pose, ee_link_)) {
        RCLCPP_INFO(get_logger(), "[Track] no IK at camera height %.2f m", h);
        continue;
      }

      moveit::planning_interface::MoveGroupInterface::Plan plan;
      if (move_group_->plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_INFO(get_logger(), "[Track] IK ok but no plan at camera height %.2f m", h);
        continue;
      }
      if (move_group_->execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_WARN(get_logger(), "[Track] execution failed at camera height %.2f m", h);
        return false;
      }

      if (i > 0) {
        RCLCPP_WARN(get_logger(), "[Track] tracked at reduced camera height %.2f m (nominal %.2f)",
                    h, camera_height_);
      }
      return true;
    }

    RCLCPP_WARN(get_logger(), "[Track] no feasible pose from %.2f m down to %.2f m",
                camera_height_, track_height_floor_);
    return false;
  }

  // === MoveIt named poses ===================================================

  bool move_arm_to_named(const char* name)
  {
    if (!move_group_) return false;

    RCLCPP_INFO(get_logger(), "Moving arm to named state '%s'", name);
    move_group_->setStartStateToCurrentState();
    if (!move_group_->setNamedTarget(name)) {
      RCLCPP_WARN(get_logger(), "Named target '%s' not found for group '%s'",
                  name, planning_group_.c_str());
      return false;
    }

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (move_group_->plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "No plan found to '%s'", name);
      return false;
    }
    if (move_group_->execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_WARN(get_logger(), "Execution to '%s' failed", name);
      return false;
    }
    return true;
  }

  bool move_arm_to_search_pose() { return move_arm_to_named("Search"); }
  bool move_arm_to_stow_pose()   { return move_arm_to_named("Sleep");  }

  // === YOLO DetectTarget client =============================================

  bool call_detect_target(double min_conf, double &x, double &y, const std::string &mode = "move")
  {
    double nx1, ny1, nx2, ny2;
    return call_detect_target(min_conf, x, y, nx1, ny1, nx2, ny2, mode);
  }

  // Full overload: center + two nearest bbox corners (arm base frame). mode is "move" (full
  // frame) or "move_zoom" (center crop). Also stores the box's angular size for the next ray.
  bool call_detect_target(double min_conf, double &x, double &y,
                          double &near_x1, double &near_y1,
                          double &near_x2, double &near_y2,
                          const std::string &mode = "move")
  {
    init_detect_client_if_needed();
    if (!detect_client_) return false;

    if (!detect_client_->wait_for_action_server(2s)) {
      RCLCPP_WARN(get_logger(), "detect_target action server not available");
      return false;
    }

    auto goal_msg = DetectTarget::Goal();
    goal_msg.mode = mode;
    goal_msg.min_confidence = static_cast<float>(min_conf);

    auto future_goal = detect_client_->async_send_goal(goal_msg, DetectClient::SendGoalOptions());
    if (future_goal.wait_for(15s) != std::future_status::ready) {
      RCLCPP_WARN(get_logger(), "Timeout waiting for detect_target goal response");
      return false;
    }
    auto goal_handle = future_goal.get();
    if (!goal_handle) {
      RCLCPP_WARN(get_logger(), "detect_target goal rejected");
      return false;
    }

    auto result_future = detect_client_->async_get_result(goal_handle);
    if (result_future.wait_for(15s) != std::future_status::ready) {
      RCLCPP_WARN(get_logger(), "Timeout waiting for detect_target result");
      return false;
    }

    auto result = result_future.get().result;
    if (!result || !result->found) {
      RCLCPP_INFO(get_logger(), "detect_target: no target found");
      return false;
    }

    x = result->x_base;   y = result->y_base;
    near_x1 = result->near_x1; near_y1 = result->near_y1;
    near_x2 = result->near_x2; near_y2 = result->near_y2;
    last_det_size_rad_ = (result->focal_px > 0.0f) ? result->box_px / result->focal_px : 0.0;
    const double rn = std::sqrt(result->ray_x * result->ray_x + result->ray_y * result->ray_y +
                                result->ray_z * result->ray_z);
    last_det_has_ray_ = rn > 0.5;
    if (last_det_has_ray_) {
      last_det_ray_[0] = result->ray_x / rn;
      last_det_ray_[1] = result->ray_y / rn;
      last_det_ray_[2] = result->ray_z / rn;
    }
    // base_footprint is level, so the ray's depression is asin(-z).
    last_det_high_ = last_det_has_ray_ && std::asin(-last_det_ray_[2]) < min_depression_;

    RCLCPP_INFO(get_logger(),
      "detect_target [%s]: (%.2f, %.2f) footprint, corners (%.2f,%.2f) (%.2f,%.2f), box %.0f px / f %.0f px, "
      "ray (%.3f, %.3f, %.3f)%s",
      mode.c_str(), x, y, near_x1, near_y1, near_x2, near_y2, result->box_px, result->focal_px,
      result->ray_x, result->ray_y, result->ray_z, last_det_high_ ? " above horizon" : "");
    return true;
  }

  // === Visual-servo track service (scaffolding for FINAL_POSITIONING) =======

  bool call_track_servo_start(double odom_x, double odom_y)
  {
    init_track_client_if_needed();
    if (!track_client_ || !track_client_->wait_for_service(2s)) {
      RCLCPP_WARN(get_logger(), "track_target service not available");
      return false;
    }

    auto request = std::make_shared<TrackTarget::Request>();
    request->enable = true;
    request->target.header.frame_id = "odom";
    request->target.header.stamp = this->now();
    request->target.point.x = odom_x;
    request->target.point.y = odom_y;

    auto fut = track_client_->async_send_request(request);
    if (fut.wait_for(1s) != std::future_status::ready) return false;
    auto res = fut.get();
    return res && res->accepted;
  }

  bool call_track_servo_stop()
  {
    init_track_client_if_needed();
    if (!track_client_ || !track_client_->wait_for_service(2s)) {
      RCLCPP_WARN(get_logger(), "track_target service not available");
      return false;
    }

    auto request = std::make_shared<TrackTarget::Request>();
    request->enable = false;
    request->target.header.frame_id = "odom";
    request->target.header.stamp = this->now();

    auto fut = track_client_->async_send_request(request);
    if (fut.wait_for(1s) != std::future_status::ready) return false;
    auto res = fut.get();
    return res && res->accepted;
  }

  // === Nav2 "step" toward target ============================================

  bool step_nav2_towards_target(double target_x_odom, double target_y_odom,
                                double desired_dist, double dist_tolerance)
  {
    init_nav2_client_if_needed();
    if (!nav2_client_) {
      RCLCPP_ERROR(get_logger(), "Nav2 client not initialized");
      return false;
    }

    double rx, ry, ryaw;
    if (!get_robot_pose_odom(rx, ry, ryaw)) return false;

    double dx = target_x_odom - rx;
    double dy = target_y_odom - ry;
    double dist = std::sqrt(dx*dx + dy*dy);
    RCLCPP_INFO(get_logger(), "Nav step: current dist to target = %.3f m", dist);

    if (dist <= desired_dist + dist_tolerance) {
      RCLCPP_INFO(get_logger(), "Already within %.2f +/- %.2f m, skipping Nav2 step",
                  desired_dist, dist_tolerance);
      return true;
    }

    double vx = dx / dist, vy = dy / dist;
    double goal_dist_from_robot = dist - desired_dist;

    if (goal_dist_from_robot > max_trusted_travel_ ){
      RCLCPP_WARN(get_logger(), "Nav2 step capped at %.2f m; re-assessing after the step", max_trusted_travel_);
      goal_dist_from_robot = max_trusted_travel_;
    }

    RCLCPP_INFO(get_logger(), "[DEBUGG] goal dist from robot = %.2f",
                  goal_dist_from_robot);
    double gx = rx + vx * goal_dist_from_robot;
    double gy = ry + vy * goal_dist_from_robot;
    double goal_yaw = std::atan2(dy, dx);
    return nav2_goto(gx, gy, goal_yaw);
  }

  // Send one NavigateToPose goal in odom and wait for the result.
  bool nav2_goto(double gx, double gy, double goal_yaw)
  {
    init_nav2_client_if_needed();
    if (!nav2_client_) {
      RCLCPP_ERROR(get_logger(), "Nav2 client not initialized");
      return false;
    }

    geometry_msgs::msg::PoseStamped goal_pose;
    goal_pose.header.frame_id = "odom";
    goal_pose.header.stamp = rclcpp::Time(0);   // latest transform each replan
    goal_pose.pose.position.x = gx;
    goal_pose.pose.position.y = gy;
    goal_pose.pose.orientation.w = std::cos(goal_yaw * 0.5);
    goal_pose.pose.orientation.z = std::sin(goal_yaw * 0.5);

    if (!nav2_client_->wait_for_action_server(5s)) {
      RCLCPP_WARN(get_logger(), "Nav2 NavigateToPose server not available");
      return false;
    }

    NavigateToPose::Goal goal_msg;
    goal_msg.pose = goal_pose;

    auto future_goal = nav2_client_->async_send_goal(goal_msg, Nav2Client::SendGoalOptions());
    auto goal_handle = future_goal.get();
    if (!goal_handle) {
      RCLCPP_WARN(get_logger(), "Nav2 goal rejected");
      return false;
    }

    auto code = nav2_client_->async_get_result(goal_handle).get().code;
    RCLCPP_INFO(get_logger(), "Nav2 NavigateToPose result code: %d", static_cast<int>(code));
    return code == rclcpp_action::ResultCode::SUCCEEDED;
  }

  // === Base rotation (closed-loop on /odom yaw) =============================

  static double normalize_angle(double a)
  {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
  }

  // Rotate the base by a RELATIVE yaw, closed-loop on the /odom cache (fresh,
  // no TF buffer, no map-frame composition). A stop-lead cuts the command
  // early so the body's spin-down coast lands on target instead of overshooting.
  bool rotate_base_relative(double delta_rad, double ang_speed = 0.5)
  {
    if (!cmd_vel_pub_) return false;
    if (std::fabs(delta_rad) < 1e-3) return true;

    double x0, y0, yaw_start;
    if (!get_robot_pose_odom_fast(x0, y0, yaw_start)) {
      RCLCPP_WARN(get_logger(), "[Rotate] no /odom yaw yet; cannot rotate");
      return false;
    }

    const double yaw_goal   = normalize_angle(yaw_start + delta_rad);
    const double stop_lead   = rotation_stop_lead_s_ * ang_speed;   // rad
    const double timeout_s   = (std::fabs(delta_rad) / ang_speed) * 3.0 + 2.0;

    RCLCPP_INFO(get_logger(),
      "[Rotate] closed-loop %.1f deg (start=%.1f goal=%.1f) lead=%.3f rad",
      delta_rad * 180.0 / M_PI, yaw_start * 180.0 / M_PI, yaw_goal * 180.0 / M_PI, stop_lead);

    rclcpp::Rate rate(50.0);
    auto start_time = this->now();

    while (rclcpp::ok()) {
      if ((this->now() - start_time).seconds() > timeout_s) {
        RCLCPP_WARN(get_logger(), "[Rotate] timeout");
        break;
      }

      double rx, ry, ryaw;
      if (!get_robot_pose_odom_fast(rx, ry, ryaw)) { rate.sleep(); continue; }

      double err = normalize_angle(yaw_goal - ryaw);
      if (std::fabs(err) < yaw_tolerance_rad_ + stop_lead) break;

      geometry_msgs::msg::Twist cmd;
      cmd.angular.z = (err > 0.0) ? ang_speed : -ang_speed;
      cmd_vel_pub_->publish(cmd);
      rate.sleep();
    }

    cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});   // stop
    rclcpp::sleep_for(400ms);                             // settle before read

    double x1, y1, yaw_after;
    if (get_robot_pose_odom_fast(x1, y1, yaw_after)) {
      RCLCPP_INFO(get_logger(),
        "[Rotate] commanded %.1f deg, achieved %.1f deg, residual %.1f deg",
        delta_rad * 180.0 / M_PI,
        normalize_angle(yaw_after - yaw_start) * 180.0 / M_PI,
        normalize_angle(yaw_goal - yaw_after) * 180.0 / M_PI);
    }
    return true;
  }

  void go_prone()
  {
    go2_interfaces::msg::WebRtcReq msg;
    msg.api_id = 1005;
    msg.topic  = "rt/api/sport/request";
    webrtc_pub_->publish(msg);
    RCLCPP_INFO(get_logger(), "[Prone] going prone");
  }

  // Wait until the body has dropped below the prone height and stopped moving
  // vertically, so the re-aim uses the final prone pose.
  bool wait_for_prone()
  {
    rclcpp::Rate rate(20.0);
    auto start = this->now();
    double z_prev = 0.0;
    int still = 0;
    while (rclcpp::ok() && (this->now() - start).seconds() < prone_timeout_s_) {
      double z;
      {
        std::lock_guard<std::mutex> lock(odom_mutex_);
        z = odom_z_;
      }
      if (z < prone_height_ && std::fabs(z - z_prev) < 0.003) {
        if (++still >= 10) {   // 0.5 s with no vertical motion
          RCLCPP_INFO(get_logger(), "[Prone] settled at z=%.3f m", z);
          return true;
        }
      } else {
        still = 0;
      }
      z_prev = z;
      rate.sleep();
    }
    RCLCPP_WARN(get_logger(), "[Prone] did not settle within %.1f s", prone_timeout_s_);
    return false;
  }

  // Compute the side-approach geometry from a base_link-relative target, rotate
  // to face the offset heading, and output the forward drive distance. Both
  // rotation and drive are widened by the target's near-edge half-width so the
  // robot clears the target's physical footprint, not just its center point.
  bool rotate_to_side_offset(
    double target_x_bl, double target_y_bl,
    double near1_x_bl, double near1_y_bl,
    double near2_x_bl, double near2_y_bl,
    double &drive_dist, double ang_speed = 0.60)
  {
    double remain_dist = std::sqrt(target_x_bl*target_x_bl + target_y_bl*target_y_bl);
    if (remain_dist < 1e-6) { drive_dist = 0.0; return true; }

    // Bearing to target relative to current heading (0 = straight ahead),
    // since the target is already expressed in base_link.
    double theta_rel = std::atan2(target_y_bl, target_x_bl);

    double edge_dx = near2_x_bl - near1_x_bl;
    double edge_dy = near2_y_bl - near1_y_bl;
    double edge_half_width = 0.5 * std::sqrt(edge_dx*edge_dx + edge_dy*edge_dy);

    const double s = side_offset_ + edge_half_width;
    double angle_to_goal = std::atan2(s, remain_dist);

    

    double s_sq_diff = remain_dist*remain_dist - s*s;
    if (s_sq_diff < 0.0) {
      RCLCPP_WARN(get_logger(),
        "[VelocityApproach] offset (%.3f) exceeds remaining distance (%.3f); no drive, no turn",
        s, remain_dist);
      drive_dist = 0.0;
      return true;
    }
    drive_dist = std::sqrt(s_sq_diff);

    // Far from the target: stop partway along the side-pass line with the target
    // at checkpoint_target_, so the next detection is closer and less occluded.
    if (remain_dist > checkpoint_trigger_ && checkpoint_target_ > s) {
      drive_dist -= std::sqrt(checkpoint_target_*checkpoint_target_ - s*s);
    }

    // Two candidate relative turns; take the smaller-magnitude one.
    double delta_left  = normalize_angle(theta_rel - angle_to_goal);
    double delta_right = normalize_angle(theta_rel + angle_to_goal);

    //add two to account for unbalanced lean at these short movement distances
    double delta = (std::fabs(delta_left) < std::fabs(delta_right)) ? (delta_left) : (delta_right);



    RCLCPP_INFO(get_logger(),
      "[VelocityApproach] center_dist=%.3f edge_hw=%.3f offset=%.3f drive=%.3f turn=%.1f deg",
      remain_dist, edge_half_width, s, drive_dist, delta * 180.0 / M_PI);

    return rotate_base_relative(delta, ang_speed);
  }

  // Drive straight by a signed distance (positive forward, negative reverse),
  // closed-loop on /odom displacement. Speed ramps down near the end and the
  // command stops a lead early, so /odom latency and body coast land on target.
  bool drive_straight(double dist, double max_speed = 0.30)
  {
    if (!cmd_vel_pub_) {
      RCLCPP_WARN(get_logger(), "cmd_vel publisher not initialized");
      return false;
    }
    const double travel = std::fabs(dist);
    if (travel < 1e-3) return true;

    double x0, y0, yaw0;
    if (!get_robot_pose_odom_fast(x0, y0, yaw0)) {
      RCLCPP_WARN(get_logger(), "[Drive] no /odom yet; cannot drive");
      return false;
    }

    const double sign      = (dist >= 0.0) ? 1.0 : -1.0;
    const double timeout_s = (travel / drive_min_speed_) * 2.0 + 2.0;

    RCLCPP_INFO(get_logger(), "[Drive] closed-loop %s %.3f m",
                sign > 0.0 ? "forward" : "reverse", travel);

    rclcpp::Rate rate(50.0);
    auto start = this->now();
    while (rclcpp::ok()) {
      if ((this->now() - start).seconds() > timeout_s) {
        RCLCPP_WARN(get_logger(), "[Drive] timeout");
        break;
      }

      double x, y, yaw;
      if (!get_robot_pose_odom_fast(x, y, yaw)) { rate.sleep(); continue; }

      const double remaining = travel - std::hypot(x - x0, y - y0);
      const double speed = std::clamp(drive_ramp_gain_ * remaining, drive_min_speed_, max_speed);
      if (remaining < speed * drive_stop_lead_s_) break;

      geometry_msgs::msg::Twist cmd;
      cmd.linear.x = sign * speed;
      cmd_vel_pub_->publish(cmd);
      rate.sleep();
    }

    cmd_vel_pub_->publish(geometry_msgs::msg::Twist{});   // stop
    rclcpp::sleep_for(400ms);                             // settle before read

    double x1, y1, yaw1;
    if (get_robot_pose_odom_fast(x1, y1, yaw1)) {
      const double achieved = std::hypot(x1 - x0, y1 - y0);
      RCLCPP_INFO(get_logger(), "[Drive] commanded %.3f m, achieved %.3f m, residual %.3f m",
                  travel, achieved, travel - achieved);
    }
    return true;
  }

  // === Full-scan sweep (detection phase) ====================================

  bool run_full_scan_sweep(
    const std::shared_ptr<ScanGoalHandle> &goal_handle,
    std::shared_ptr<const ScanArea::Goal> goal,
    double &target_x_odom, double &target_y_odom,
    double &x_base_det, double &y_base_det)
  {
    int min_steps = goal->num_steps;
    if (min_steps <= 1) min_steps = 2;

    double start_angle = goal->start_angle;
    double end_angle   = goal->end_angle;

    auto feedback = std::make_shared<ScanArea::Feedback>();

    // Full-frame levels first (steep, near), then center-crop levels (shallow, far). Each level
    // has its own waist step count so neighbouring frames overlap.
    const auto levels = plan_scan_levels(std::fabs(end_angle - start_angle), min_steps);
    int total_steps = 0;
    for (const auto &L : levels) total_steps += L.waist_steps;
    int steps_done = 0;

    int iteration = 0;
    for (size_t level = 0; level < levels.size(); ++level) {
      const auto &L = levels[level];
      const std::string mode = L.zoom ? "move_zoom" : "move";
      const int steps = L.waist_steps;
      const double step = (end_angle - start_angle) / static_cast<double>(steps - 1);

      if (!move_wrist_to(L.wrist)) {
        RCLCPP_WARN(get_logger(), "Could not move wrist to level %zu; skipping", level);
        steps_done += steps;
        continue;
      }
      double d_meas, h_meas;
      if (get_camera_depression(d_meas, h_meas) && L.depression != 0.0 &&
          std::fabs(d_meas - L.depression) > 2.0 * M_PI / 180.0) {
        RCLCPP_WARN(get_logger(), "[Scan] level %zu axis %.1f deg down, planned %.1f deg",
                    level, d_meas * 180.0 / M_PI, L.depression * 180.0 / M_PI);
      }

      for (int i = 0; i < steps; ++i) {
        double angle = (iteration % 2 == 0)
          ? start_angle + step * static_cast<double>(i)
          : end_angle   - step * static_cast<double>(i);

        feedback->current_angle = static_cast<float>(angle);
        feedback->progress = static_cast<float>(
          100.0 * static_cast<double>(steps_done + i) / static_cast<double>(std::max(1, total_steps - 1)));
        goal_handle->publish_feedback(feedback);

        if (goal_handle->is_canceling()) return false;

        if (!move_base_to(angle)) {
          RCLCPP_WARN(get_logger(), "Joint move failed for this step, skipping.");
          continue;
        }

        rclcpp::sleep_for(40ms);

        double xb, yb;
        if (!call_detect_target(goal->min_confidence, xb, yb, mode)) continue;

        double cand_x_odom, cand_y_odom, cand_z_odom;
        if (!detection_point_odom(xb, yb, cand_x_odom, cand_y_odom, cand_z_odom)) continue;

        // Aim the arm at the candidate, then re-detect to verify.
        auto pre_state = capture_arm_joint_state();
        track_target_once(cand_x_odom, cand_y_odom, cand_z_odom);

        double xb_verify, yb_verify;
        if (call_detect_target(goal->min_confidence, xb_verify, yb_verify, mode)) {
          double tz;
          if (!detection_point_odom(xb_verify, yb_verify, target_x_odom, target_y_odom, tz)) {
            target_x_odom = cand_x_odom;
            target_y_odom = cand_y_odom;
         }
          x_base_det = xb_verify;
          y_base_det = yb_verify;

          RCLCPP_INFO(get_logger(),
            "Sweep hit: odom (%.2f, %.2f), arm_base (%.2f, %.2f)",
            target_x_odom, target_y_odom, x_base_det, y_base_det);
          return true;
        }

        RCLCPP_INFO(get_logger(), "Verification failed; restoring pose and resuming sweep");
        restore_arm_joint_state(pre_state);
      }
      steps_done += steps;
      iteration += 1;
    }
    return false;
  }

  // === Local recovery search ================================================

  bool run_local_recovery_search(double min_confidence, double &xb_out, double &yb_out)
  {
    /// Removed the stowage of arm between target lost and recovery

    if (!track_target_once(last_known_x_odom_, last_known_y_odom_, last_known_z_odom_)) {
      RCLCPP_WARN(get_logger(), "[LocalRecovery] failed to aim arm at last known position");
      return false;
    }
    RCLCPP_INFO(get_logger(), "[LocalRecovery] pointing at last known (%.3f, %.3f)",
                last_known_x_odom_, last_known_y_odom_);
    const std::string mode = detect_mode_for(last_known_x_odom_, last_known_y_odom_);

    double center_waist, center_wrist;
    if (!get_joint_position(base_joint_name_, center_waist) ||
        !get_joint_position(wrist_joint_name_, center_wrist)) {
      RCLCPP_WARN(get_logger(), "[LocalRecovery] could not read waist/wrist state");
      return false;
    }

    const double wrist_delta = local_recovery_wrist_delta_deg_ * M_PI / 180.0;
    const double wrist_offsets[3] = { +wrist_delta, 0.0, -wrist_delta };

    const double waist_range = local_recovery_waist_range_deg_ * M_PI / 180.0;
    const int    waist_steps = std::max(2, local_recovery_waist_steps_);
    const double waist_step  = (2.0 * waist_range) / static_cast<double>(waist_steps - 1);

    for (int level = 0; level < 3; ++level) {
      double wrist_target = center_wrist + wrist_offsets[level];
      if (!move_wrist_to(wrist_target)) {
        RCLCPP_WARN(get_logger(), "[LocalRecovery] wrist move failed at level %d", level);
        continue;
      }

      for (int i = 0; i < waist_steps; ++i) {
        double waist_target = (center_waist - waist_range) + waist_step * static_cast<double>(i);
        if (!move_base_to(waist_target)) continue;

        rclcpp::sleep_for(40ms);

        double xb, yb;
        if (call_detect_target(min_confidence, xb, yb, mode)) {
          RCLCPP_INFO(get_logger(),
            "[LocalRecovery] reacquired at wrist level %d, waist %.3f rad", level, waist_target);
          xb_out = xb;
          yb_out = yb;
          return true;
        }
      }
    }
    return false;
  }

  // Aim at the current estimate, detect, and store the result as the new
  // estimate (odom) and last detection (arm base).
  bool aim_detect_update(double min_conf, ScanContext &ctx,
                         const std::shared_ptr<ScanArea::Result> &result)
  {
    double xb, yb;
    const std::string mode = detect_mode_for(ctx.target_x_odom, ctx.target_y_odom);
    if (!track_target_once(ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom) ||
        !call_detect_target(min_conf, xb, yb, mode)) {
      return false;
    }
    update_target_from_detection(xb, yb, ctx);
    ctx.x_base_last = xb; ctx.y_base_last = yb;
    result->x_base = static_cast<float>(xb);
    result->y_base = static_cast<float>(yb);
    return true;
  }

  // After a base move: re-acquire the target, then re-aim at the refined
  // estimate and detect again so the stored position comes from a centred,
  // unclipped view. False only if the target is not seen at all.
  bool refine_target(double min_conf, ScanContext &ctx,
                     const std::shared_ptr<ScanArea::Result> &result)
  {
    if (!aim_detect_update(min_conf, ctx, result)) return false;
    if (!aim_detect_update(min_conf, ctx, result)) {
      RCLCPP_WARN(get_logger(), "[Refine] centred re-detect failed; keeping first detection");
    }
    return true;
  }

  // === Core Scan implementation (FSM dispatch) ==============================

  void execute_scan(const std::shared_ptr<ScanGoalHandle> goal_handle)
  {
    auto goal = goal_handle->get_goal();
    auto result = std::make_shared<ScanArea::Result>();
    result->found = false;

    init_move_group_if_needed();
    init_detect_client_if_needed();
    init_nav2_client_if_needed();
    init_track_client_if_needed();
    init_gps_gate_client_if_needed();

    if (!move_group_) {
      RCLCPP_ERROR(get_logger(), "MoveGroupInterface not initialized; aborting scan.");
      goal_handle->abort(result);
      return;   // GPS never cut out here -- nothing to restore
    }

    cut_out_gps();
    GpsGateGuard gps_guard(this);   // restores GPS on every exit below

    ScanContext ctx;
    ctx.max_sweeps_effective = max_sweeps_;
    ScanState state = ScanState::FULL_SCAN;

    while (rclcpp::ok()) {
      if (goal_handle->is_canceling()) {
        move_arm_to_stow_pose();
        goal_handle->canceled(result);
        return;
      }

      switch (state) {

        case ScanState::FULL_SCAN: {
          ctx.sweep_count++;
          RCLCPP_INFO(get_logger(), "[FULL_SCAN] sweep #%d (max_effective=%d)",
                      ctx.sweep_count, ctx.max_sweeps_effective);

          if (!move_arm_to_search_pose()) {
            RCLCPP_WARN(get_logger(), "Could not move into search pose");
            state = ScanState::ABORTED;
            break;
          }

          double tx, ty, xb, yb;
          bool verified = run_full_scan_sweep(goal_handle, goal, tx, ty, xb, yb);

          if (goal_handle->is_canceling()) {
            move_arm_to_stow_pose();
            goal_handle->canceled(result);
            return;
          }

          if (verified) {
            // New acquisition: start a fresh ray set from the verified detection
            // (arm is still at the verification pose).
            ctx.rays.clear();
            ctx.triangulated = false;
            ctx.planner_moves = 0;
            ctx.cap_hits = 0;
            ctx.z_localised = false;
            ctx.z_from_seq = -1;
            ctx.target_x_odom = tx; ctx.target_y_odom = ty; ctx.target_z_odom = 0.0;
            update_target_from_detection(xb, yb, ctx);
            ctx.x_base_last = xb;   ctx.y_base_last = yb;
            has_last_known_position_ = true;
            ctx.max_sweeps_effective = 5;

            double rx, ry, ryaw;
            ctx.r0 = get_robot_pose_odom(rx, ry, ryaw)
                       ? std::hypot(ctx.target_x_odom - rx, ctx.target_y_odom - ry) : 0.0;

            result->found = true;
            result->x_base = static_cast<float>(xb);
            result->y_base = static_cast<float>(yb);
            state = ScanState::EVALUATE_DISTANCE;
          } else {
            state = (ctx.sweep_count < ctx.max_sweeps_effective)
                      ? ScanState::FULL_SCAN : ScanState::ABORTED;
          }
          break;
        }

        case ScanState::PLAN_VIEW: {
          // Move rule (protocol step 3): minimise the mean distance to the hypotheses subject to
          // P5 stop distance >= r_clear and P5 path distance >= R', over a grid around the robot.
          ctx.planner_moves++;
          double rx, ry, ryaw;
          if (!get_robot_pose_odom(rx, ry, ryaw)) {
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          // A single ray with no usable range (above the horizon, or no cloud): fixed baseline.
          const bool high = !ctx.triangulated && !ctx.rays.empty() &&
                            ray_depression(ctx.rays.back()) < min_depression_;
          if (high || !build_hypotheses(ctx)) {
            RCLCPP_WARN(get_logger(), "[PLAN_VIEW] single ray gives no range (%s); %.1f m baseline step",
                        high ? "above horizon" : "no hypotheses", baseline_);
            state = ScanState::BASELINE_STEP;
            break;
          }
          publish_hypotheses(ctx.planner_moves);

          const nv::Move m = nv::plan_move(hyps_, rx, ry, move_params_, make_blocked_check());
          if (!m.valid) {
            RCLCPP_WARN(get_logger(), "[PLAN_VIEW] no unblocked stop (%d blocked)", m.n_blocked);
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          RCLCPP_INFO(get_logger(),
            "[PLAN_VIEW] move %d (%s): robot (%.3f, %.3f) -> (%.3f, %.3f) yaw %.1f deg; mean dist %.2f m, "
            "P5 dist %.2f m, P5 path %.2f m, travel %.2f m; %d feasible, %d blocked; r0 %.2f m",
            ctx.planner_moves, m.feasible ? "feasible" : "least-violating", rx, ry, m.x, m.y,
            m.yaw * 180.0 / M_PI, m.mean_range, m.r_fin, m.path_p, m.travel, m.n_feasible,
            m.n_blocked, ctx.r0);
          publish_stop(m.x, m.y, m.yaw);

          move_arm_to_stow_pose();
          if (!nav2_goto(m.x, m.y, m.yaw)) {
            RCLCPP_WARN(get_logger(), "[PLAN_VIEW] Nav2 goal failed");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          rclcpp::sleep_for(1s);   // let the estimator settle before re-aiming

          // Before triangulation, re-aim at the hypothesis median rather than the single ray's
          // ground point. A failed Nav2 goal above leaves the single-ray point for recovery.
          if (!ctx.triangulated) {
            std::vector<double> xs, ys;
            for (const auto &q : hyps_) { xs.push_back(q.x); ys.push_back(q.y); }
            ctx.target_x_odom = nv::percentile(xs, 50.0);
            ctx.target_y_odom = nv::percentile(ys, 50.0);
          }

          state = refine_target(goal->min_confidence, ctx, result)
                    ? ScanState::EVALUATE_DISTANCE : ScanState::LOCAL_RECOVERY;
          break;
        }

        case ScanState::APPROACH_LINE: {
          // Localised (sigma_r <= sigma_need, protocol step 8): the move rule restricted to the
          // line toward the estimate, from D0 = r_clear + 1.645 sigma_r outward.
          ctx.planner_moves++;
          double rx, ry, ryaw;
          if (!get_robot_pose_odom(rx, ry, ryaw) || !build_hypotheses(ctx)) {
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          publish_hypotheses(ctx.planner_moves);
          const double sigma_r = range_sigma_from(ctx, rx, ry);
          const nv::Move m = nv::plan_approach_line(hyps_, rx, ry, ctx.target_x_odom, ctx.target_y_odom,
                                                    sigma_r, move_params_, make_blocked_check());
          if (!m.valid) {
            RCLCPP_WARN(get_logger(), "[APPROACH_LINE] no stop on the line (%d blocked); full move rule",
                        m.n_blocked);
            ctx.planner_moves--;   // PLAN_VIEW counts this move
            state = ScanState::PLAN_VIEW;
            break;
          }
          RCLCPP_INFO(get_logger(),
            "[APPROACH_LINE] move %d: sigma_r %.3f m, D0 %.3f m, stop %.3f m from estimate at "
            "(%.3f, %.3f); P5 dist %.2f m, P5 path %.2f m, travel %.2f m",
            ctx.planner_moves, sigma_r, move_params_.r_clear + move_params_.z_quantile * sigma_r,
            std::hypot(ctx.target_x_odom - m.x, ctx.target_y_odom - m.y), m.x, m.y, m.r_fin, m.path_p,
            m.travel);
          publish_stop(m.x, m.y, m.yaw);

          move_arm_to_stow_pose();
          if (!nav2_goto(m.x, m.y, m.yaw)) {
            RCLCPP_WARN(get_logger(), "[APPROACH_LINE] Nav2 goal failed");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          rclcpp::sleep_for(1s);

          state = refine_target(goal->min_confidence, ctx, result)
                    ? ScanState::EVALUATE_DISTANCE : ScanState::LOCAL_RECOVERY;
          break;
        }

        case ScanState::BASELINE_STEP: {
          // Step baseline_ sideways, perpendicular to the latest bearing, to the first unblocked
          // side, facing along the bearing; then re-detect and triangulate.
          double rx, ry, ryaw;
          if (ctx.rays.empty() || !get_robot_pose_odom(rx, ry, ryaw)) {
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          const Ray &r = ctx.rays.back();
          const double bearing = std::atan2(r.u[1], r.u[0]);
          const double nx = -std::sin(bearing), ny = std::cos(bearing);
          auto blocked = make_blocked_check();
          double gx = rx + baseline_ * nx, gy = ry + baseline_ * ny;
          if (blocked(gx, gy)) {
            gx = rx - baseline_ * nx;
            gy = ry - baseline_ * ny;
            if (blocked(gx, gy)) {
              RCLCPP_WARN(get_logger(), "[BASELINE_STEP] both sides blocked");
              state = ScanState::LOCAL_RECOVERY;
              break;
            }
          }
          RCLCPP_INFO(get_logger(), "[BASELINE_STEP] (%.3f, %.3f) -> (%.3f, %.3f), bearing %.1f deg",
                      rx, ry, gx, gy, bearing * 180.0 / M_PI);
          publish_stop(gx, gy, bearing);

          move_arm_to_stow_pose();
          if (!nav2_goto(gx, gy, bearing)) {
            RCLCPP_WARN(get_logger(), "[BASELINE_STEP] Nav2 goal failed");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }
          rclcpp::sleep_for(1s);

          state = refine_target(goal->min_confidence, ctx, result)
                    ? ScanState::EVALUATE_DISTANCE : ScanState::LOCAL_RECOVERY;
          break;
        }

        case ScanState::EVALUATE_DISTANCE: {
          double rx, ry, ryaw;
          if (!get_robot_pose_odom(rx, ry, ryaw)) {
            RCLCPP_WARN(get_logger(), "[EVALUATE_DISTANCE] failed to get robot pose");
            state = ScanState::ABORTED;
            break;
          }

          double dx = ctx.target_x_odom - rx;
          double dy = ctx.target_y_odom - ry;
          ctx.current_distance_to_target = std::sqrt(dx*dx + dy*dy);

          const double sigma_r = ctx.triangulated ? range_sigma_from(ctx, rx, ry) : -1.0;

          RCLCPP_INFO(get_logger(),
            "[EVALUATE_DISTANCE] dist=%.3f z=%.3f rays=%zu sigma_r=%.3f moves=%d "
            "(hand-off %.2f, sigma_need %.3f, final %.2f)",
            ctx.current_distance_to_target, ctx.target_z_odom, ctx.rays.size(), sigma_r,
            ctx.planner_moves, handoff_range_, sigma_need_, desired_final_distance_);

          // Protocol step 7. Inside the goal band: close-range stage. Localised: approach line.
          // Otherwise: full move rule. The move cap is a fault safeguard: local recovery the first
          // time, abort the second.
          if (ctx.current_distance_to_target <= desired_final_distance_) {
            state = ScanState::FINAL_INSPECTION;
          } else if (ctx.current_distance_to_target <= handoff_range_) {
            state = ScanState::VELOCITY_APPROACH;
          } else if (ctx.planner_moves >= max_planner_moves_) {
            RCLCPP_WARN(get_logger(), "[EVALUATE_DISTANCE] %d moves without reaching %.2f m",
                        ctx.planner_moves, handoff_range_);
            ctx.planner_moves = 0;
            state = (++ctx.cap_hits > 1) ? ScanState::ABORTED : ScanState::LOCAL_RECOVERY;
          } else if (ctx.triangulated && sigma_r <= sigma_need_) {
            state = ScanState::APPROACH_LINE;
          } else {
            state = ScanState::PLAN_VIEW;
          }
          break;
        }

        case ScanState::VELOCITY_APPROACH: {
          double xb0, yb0, near1_xb, near1_yb, near2_xb, near2_yb;
          if (!call_detect_target(goal->min_confidence, xb0, yb0,
                                  near1_xb, near1_yb, near2_xb, near2_yb)) {
            RCLCPP_WARN(get_logger(), "[VELOCITY_APPROACH] no fresh detection with corners");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }

          // Add this view's ray before the arm moves, then plan from the solved target.
          update_target_from_detection(xb0, yb0, ctx);

          move_arm_to_stow_pose();

          double target_x_bl, target_y_bl, near1_x_bl, near1_y_bl, near2_x_bl, near2_y_bl;
          bool tf_ok =
            transform_odom_point_to_base_link(ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom,
                                              target_x_bl, target_y_bl) &&
            transform_arm_point_to_base_link(near1_xb, near1_yb, near1_x_bl, near1_y_bl) &&
            transform_arm_point_to_base_link(near2_xb, near2_yb, near2_x_bl, near2_y_bl);

          if (!tf_ok) {
            RCLCPP_WARN(get_logger(), "[VELOCITY_APPROACH] failed to transform target/corners to base_link");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }

          double move_dist = 0.0;
          bool ok = rotate_to_side_offset(
                      target_x_bl, target_y_bl,
                      near1_x_bl, near1_y_bl,
                      near2_x_bl, near2_y_bl,
                      move_dist)
                 && drive_straight(move_dist);

          if (!ok) {
            RCLCPP_WARN(get_logger(), "[VELOCITY_APPROACH] rotate/drive failed");
            state = ScanState::LOCAL_RECOVERY;
            break;
          }

          if (move_dist <= 0.0 && std::fabs(target_x_bl) >= 0.02) {
            // Side pass infeasible: bring the target alongside instead
            // (forward if ahead, reverse if the robot overshot it).
            drive_straight(target_x_bl);
          }

          rclcpp::sleep_for(1s);   // let the estimator settle before re-aiming

          state = refine_target(goal->min_confidence, ctx, result)
                    ? ScanState::EVALUATE_DISTANCE : ScanState::LOCAL_RECOVERY;
          break;
        }

        case ScanState::LOCAL_RECOVERY: {
          double xb, yb;
          if (run_local_recovery_search(goal->min_confidence, xb, yb)) {
            update_target_from_detection(xb, yb, ctx);
            ctx.x_base_last = xb; ctx.y_base_last = yb;
            result->x_base = static_cast<float>(xb);
            result->y_base = static_cast<float>(yb);
            state = ScanState::EVALUATE_DISTANCE;
          } else {
            RCLCPP_WARN(get_logger(), "[LocalRecovery] exhausted, returning to FULL_SCAN");
            state = ScanState::FULL_SCAN;
          }
          break;
        }

        case ScanState::FINAL_INSPECTION: {
          track_target_once(ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom);

          double xb, yb;
          if (call_detect_target(goal->min_confidence, xb, yb)) {
            result->x_base = static_cast<float>(xb);
            result->y_base = static_cast<float>(yb);
          }
          result->found = true;
          state = ScanState::COMPLETE;
          break;
        }

        case ScanState::COMPLETE: {
          RCLCPP_INFO(get_logger(), "Scan complete: target at (%.3f, %.3f, z=%.3f) odom, %zu rays",
                      ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom, ctx.rays.size());
          // Stow, lie down, then re-aim from the prone pose for construct_target.
          move_arm_to_stow_pose();
          go_prone();
          wait_for_prone();
          if (!track_target_once(ctx.target_x_odom, ctx.target_y_odom, ctx.target_z_odom)) {
            RCLCPP_WARN(get_logger(), "[Prone] re-aim failed; arm left stowed");
          }
          goal_handle->succeed(result);
          return;
        }

        case ScanState::ABORTED: {
          if (has_last_known_position_) {
            RCLCPP_WARN(get_logger(), "Scan aborted. Last known target: (%.3f, %.3f) odom",
                        last_known_x_odom_, last_known_y_odom_);
          } else {
            RCLCPP_WARN(get_logger(), "Scan aborted. No target ever detected.");
          }
          move_arm_to_stow_pose();
          goal_handle->abort(result);
          return;
        }
      }
    }
  }

  // === Members ==============================================================
  std::string planning_group_, base_joint_name_, wrist_joint_name_;
  std::string arm_base_frame_, ee_link_, cam_link_;

  std::mutex joint_state_mutex_;
  std::map<std::string, double> latest_joint_positions_;

  double camera_height_, radius_min_, radius_max_, radius_scale_factor_;
  double side_offset_;
  double yaw_tolerance_rad_{0.05};

  double joint_move_tolerance_, joint_move_timeout_, joint_poll_rate_hz_;

  // FSM tunables
  int    max_sweeps_;
  double desired_final_distance_, nav2_switch_distance_, nav2_approach_margin_, max_trusted_travel_;
  double local_recovery_waist_range_deg_;
  int    local_recovery_waist_steps_;
  double local_recovery_wrist_delta_deg_;
  const double drive_min_speed_   = 0.20;  // m/s; floor so the Go2 actually steps
  const double drive_ramp_gain_   = 1.0;   // 1/s; speed = gain * remaining distance
  const double drive_stop_lead_s_ = 0.15;  // s of travel cut early for /odom latency + coast

  double rotation_stop_lead_s_{0.10};

  // Last known target (odom frame), persists across sweeps/aborts
  double last_known_x_odom_ = 0.0;
  double last_known_y_odom_ = 0.0;
  double last_known_z_odom_ = 0.0;
  bool   has_last_known_position_ = false;

  // YOLO move-mode results are in base_footprint (its TF lookup is
  // base_footprint -> camera_link), not the arm base.
  const std::string detect_frame_ = "base_footprint";

  // Velocity-approach checkpoint (partial side-pass step when far away)
  const double checkpoint_trigger_ = 0.70;   // partial step only beyond this range
  const double checkpoint_target_  = 0.60;   // partial step stops with the target here

  // Triangulation
  const size_t max_rays_           = 8;      // keep the most recent rays
  const double min_parallax_rad_   = 3.0 * M_PI / 180.0;  // below this, use the single ray
  const double ray_gap_tol_        = 0.15;   // m, max horizontal miss distance of a ray from the solution
  const double min_target_z_       = -0.20;  // m, plausible target height band (odom z), warning only
  const double max_target_z_       = 0.80;
  const double track_height_step_  = 0.05;
  const double track_height_floor_ = 0.30;

  // Approach protocol v2 (chance-constrained moves). Hard limit 0.50 m: the 0.75 m stop
  // constraint and the 0.55 m path constraint include the margins to it.
  const double sigma_bearing_     = 1.2 * M_PI / 180.0;    // rad per view, view-1 sideways spread
  const double sigma_bearing_cov_ = 1.2 * M_PI / 180.0;    // rad per view, covariance (1.75 alternative)
  const double eps_mean_          = 1.36 * M_PI / 180.0;   // elevation error prior (ray reads shallow)
  const double eps_sd_            = 1.22 * M_PI / 180.0;
  const double size_min_          = 0.055;   // m, box size window (60x204 and 115x306 mm pipes)
  const double size_max_          = 0.35;
  const double z_cap_             = 0.4;     // m, height cap when the size window is dropped
  const int    n_hypotheses_      = 200;
  const int    min_accepted_      = 50;      // below this the size window is dropped
  const double handoff_range_     = 0.95;    // m, r_max: outer edge of the goal band
  const double sigma_need_        = (0.95 - 0.75) / 1.645;   // m, ~0.12: straight-in lands in the band
  const int    max_planner_moves_ = 4;       // safeguard cap, not part of the rule
  const double baseline_          = 1.0;     // m, sideways step when the single ray gives no range
  const double min_depression_    = 0.5 * M_PI / 180.0;   // rays shallower than this have no ground range
  const double high_aim_range_    = 2.5;     // m, aim point along a ray above the horizon
  // r_clear, R, percentile, grid radius, grid step, travel cap, detection range, z_0.95, line step
  const nv::MoveParams move_params_{0.75, 0.55, 5.0, 4.0, 0.1, 3.0, 3.3, 1.645, 0.02};
  std::vector<nv::Hyp> hyps_;
  std::mt19937 rng_{std::random_device{}()};
  double last_det_size_rad_ = 0.0;           // angular box size of the latest detection
  double last_det_ray_[3] = {0.0, 0.0, 0.0}; // unit pixel ray of the latest detection (base_footprint)
  bool   last_det_has_ray_ = false;
  bool   last_det_high_ = false;             // latest ray at or above min_depression_ from horizontal

  int costmap_block_cost_;
  std::mutex costmap_mutex_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr costmap_;

  // Scan coverage. FOVs from the YOLO node's focal lengths: full frame 1626.56 px at 2048x1536;
  // zoom crop 1626.56 * 4656 / 2048 px (assumes the driver delivers the 4656-px capture width).
  const double search_wrist_angle_ = 1.75;
  const nv::CameraFov fov_full_{2.0 * std::atan(1024.0 / 1626.56), 2.0 * std::atan(768.0 / 1626.56)};
  const nv::CameraFov fov_zoom_{2.0 * std::atan(1024.0 / 3697.87), 2.0 * std::atan(768.0 / 3697.87)};
  const double fov_overlap_     = 4.0 * M_PI / 180.0;   // shared strip at every seam
  const double zoom_range_      = 2.0;   // m, full frame inside, center crop beyond
  const double scan_far_range_  = 4.5;   // m, farthest ground range the sweep must cover
  const int    min_zoom_levels_ = 2;
  const bool   use_zoom_        = false; // center crop too blurry (Dec 1); full frame everywhere
  const double wrist_min_ = -1.74, wrist_max_ = 2.14;   // vx300s wrist_angle limits (rad)
 

  std::string gps_gate_service_;

  // /odom cache (fresh yaw for base rotation)
  std::mutex odom_mutex_;
  double odom_x_{0.0}, odom_y_{0.0}, odom_yaw_{0.0};
  bool   have_odom_{false};

  double odom_z_{0.0};   // add beside odom_x_, odom_y_, odom_yaw_
  const double prone_height_    = 0.20;  // m; odom z below this counts as down (standing ~0.30)
  const double prone_timeout_s_ = 6.0;

  // ROS handles
  ScanServer::SharedPtr scan_server_;
  std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
  std::shared_ptr<DetectClient> detect_client_;
  std::shared_ptr<Nav2Client>   nav2_client_;
  std::shared_ptr<TrackClient>  track_client_;
  std::shared_ptr<tf2_ros::Buffer>            tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<go2_interfaces::msg::WebRtcReq>::SharedPtr webrtc_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr hyp_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr stop_pub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<interbotix_xs_msgs::msg::JointSingleCommand>::SharedPtr joint_single_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr gps_gate_client_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ArmSearchNode>();

  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  exec.spin();

  rclcpp::shutdown();
  return 0;
}