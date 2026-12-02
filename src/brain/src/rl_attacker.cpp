// RL attacker hand-over.
//
// While this robot is the striker and the game is in open play, rl_manager runs the RL dribble
// model instead of the walk model the BT drives.  Once the ball is near the opponent goal (and in
// front of the robot, within reach) it switches to the RL kick model; when the kick model ends
// (rl_manager drops back to its default walk model) or times out, a short cooldown follows and
// the dribble model is requested again if open play still holds.  A kick that has started is never
// cut short by the game state (e.g. READY after it scored): switching models mid-swing drops the
// robot.  Only its own end or kick_timeout_sec ends it.
//
// Open play = control_state 3 (auto), GC PLAY with no sub-state (no free kick / throw-in /
// corner / goal kick / penalty kick), not penalised, not waiting for the opponent's kickoff,
// not in our own kickoff before the ball has left the centre, ball known and not out, robot
// upright and RL_ACTIVE.  Leaving open play hands the robot back to the walk model, so set
// pieces, READY/SET and kickoffs stay with the vendor behaviour.
//
// The BT keeps ticking all the time.  Its velocity commands go to rl_manager's cmd_vel, which
// the dribble and kick models do not read, so nothing in the tree has to know about this.
//
// Model switches are plain model/switch_model intents.  rl_manager accepts default<->X, so
// walk<->dribble and kick->walk work as shipped; dribble->kick needs the dribble model listed as
// a hub in rl_models.yaml (model_switch_rules.hubs).  We never request a model while some other
// model (e.g. the fall-recovery one) is active, so recovery is not interrupted.
//
// Parameters (all under rl_attacker.*, off unless enable is true and this robot is listed):
//   enable, robots ("robot_01,robot_02"; empty = every robot that has enable), dribble_model,
//   walk_model, kick_model (empty = zl_io.kick_model_name), kick_goal_dist (ball to goal centre),
//   kick_ball_range / kick_ball_angle (ball relative to the robot), kick_timeout_sec,
//   kick_cooldown_sec, resend_sec, settle_sec, leave_sec, kickoff_ball_move.

#include <cmath>
#include <sstream>

#include "brain.h"
#include "utils/print.h"

using namespace std;

namespace
{
template <typename T>
T rlaParam(Brain * node, const string & name, const T & def)
{
  if (node->has_parameter(name)) {
    return node->get_parameter(name).get_value<T>();
  }
  return node->declare_parameter<T>(name, def);
}

bool listContains(const string & list, const string & name)
{
  string item;
  stringstream ss(list);
  while (getline(ss, item, ',')) {
    item.erase(0, item.find_first_not_of(" \t"));
    item.erase(item.find_last_not_of(" \t") + 1);
    if (!item.empty() && item == name) return true;
  }
  return false;
}
}  // namespace

bool Brain::rlAttackerOpenPlay(string & why)
{
  auto t = tree;
  if (t->getEntry<int>("control_state") != 3 || t->getEntry<bool>("go_manual")) { why = "not auto"; return false; }
  if (t->getEntry<string>("gc_game_state") != "PLAY") { why = "state " + t->getEntry<string>("gc_game_state"); return false; }
  if (t->getEntry<string>("gc_game_sub_state_type") != "NONE") { why = "set piece " + t->getEntry<string>("gc_game_sub_state_type"); return false; }
  if (t->getEntry<bool>("gc_is_under_penalty")) { why = "penalised"; return false; }
  if (t->getEntry<string>("player_role") != "striker") { why = "role " + t->getEntry<string>("player_role"); return false; }
  if (t->getEntry<bool>("wait_for_opponent_kickoff")) { why = "opponent kickoff"; return false; }
  if (data->isKickingOff && hypot(data->ball.posToField.x, data->ball.posToField.y) < rla.kickoffBallMove) {
    why = "our kickoff";
    return false;
  }
  if (!t->getEntry<bool>("ball_location_known")) { why = "ball unknown"; return false; }
  if (t->getEntry<bool>("ball_out")) { why = "ball out"; return false; }
  if (data->recoveryState == RobotRecoveryState::HAS_FALLEN) { why = "fallen"; return false; }
  if (client->zlState() != robot_io::ZL_RL_ACTIVE) { why = "zl state " + to_string(client->zlState()); return false; }
  why = "open play";
  return true;
}

bool Brain::rlAttackerKickReady()
{
  const double gx = config->fieldDimensions.length / 2.0;
  const auto & b = data->ball;
  if (msecsSince(b.timePoint) > kBallFreshMs) return false;
  if (b.posToField.x > gx) return false;  // already in / behind the goal
  return hypot(gx - b.posToField.x, b.posToField.y) < rla.kickGoalDist
         && b.range < rla.kickBallRange
         && fabs(atan2(b.posToRobot.y, b.posToRobot.x)) < rla.kickBallAngle;
}

void Brain::updateRLAttacker()
{
  if (!rla.loaded) {
    rla.loaded = true;
    const bool enable = rlaParam<bool>(this, "rl_attacker.enable", false);
    const string robots = rlaParam<string>(this, "rl_attacker.robots", "");
    rla.enabled = enable && (robots.empty() || listContains(robots, config->get_robot_name()));
    rla.dribbleModel = rlaParam<string>(this, "rl_attacker.dribble_model", "z01_dribble");
    rla.walkModel = rlaParam<string>(this, "rl_attacker.walk_model", "z01_pa_walk");
    rla.kickModel = rlaParam<string>(this, "rl_attacker.kick_model", "");
    if (rla.kickModel.empty()) {
      rla.kickModel = has_parameter("zl_io.kick_model_name")
                        ? get_parameter("zl_io.kick_model_name").as_string() : string("t4_kicking");
    }
    rla.kickGoalDist = rlaParam<double>(this, "rl_attacker.kick_goal_dist", rla.kickGoalDist);
    rla.kickBallRange = rlaParam<double>(this, "rl_attacker.kick_ball_range", rla.kickBallRange);
    rla.kickBallAngle = rlaParam<double>(this, "rl_attacker.kick_ball_angle", rla.kickBallAngle);
    rla.kickTimeoutSec = rlaParam<double>(this, "rl_attacker.kick_timeout_sec", rla.kickTimeoutSec);
    rla.kickCooldownSec = rlaParam<double>(this, "rl_attacker.kick_cooldown_sec", rla.kickCooldownSec);
    rla.resendSec = rlaParam<double>(this, "rl_attacker.resend_sec", rla.resendSec);
    rla.settleSec = rlaParam<double>(this, "rl_attacker.settle_sec", rla.settleSec);
    rla.leaveSec = rlaParam<double>(this, "rl_attacker.leave_sec", rla.leaveSec);
    rla.kickoffBallMove = rlaParam<double>(this, "rl_attacker.kickoff_ball_move", rla.kickoffBallMove);
    rla.modeSince = now().seconds();
    RCLCPP_INFO(get_logger(), "[rl_attacker] %s: dribble=%s walk=%s kick=%s kick_goal_dist=%.2f",
                rla.enabled ? "ON" : "off", rla.dribbleModel.c_str(), rla.walkModel.c_str(),
                rla.kickModel.c_str(), rla.kickGoalDist);
  }
  if (!rla.enabled) return;

  const double t = now().seconds();
  const string active = client->activeModel();
  if (active.empty()) return;  // no rl_manager status yet

  auto setMode = [&](const string & m, const string & why) {
    if (m == rla.mode) return;
    RCLCPP_INFO(get_logger(), "[rl_attacker] %s -> %s (%s; active=%s ball=(%.2f,%.2f) range=%.2f)",
                rla.mode.c_str(), m.c_str(), why.c_str(), active.c_str(),
                data->ball.posToField.x, data->ball.posToField.y, data->ball.range);
    log->log("rl_attacker", format("%s -> %s (%s)", rla.mode.c_str(), m.c_str(), why.c_str()));
    rla.mode = m;
    rla.modeSince = t;
    rla.lastRequest = 0.0;
    rla.kickSeen = false;
  };
  auto request = [&](const string & model) {
    if (active == model || t - rla.lastRequest < rla.resendSec) return;
    // never take the robot from a model we do not own (fall recovery, motions, ...)
    if (active != rla.walkModel && active != rla.dribbleModel && active != rla.kickModel) return;
    client->switchModel(model);
    rla.lastRequest = t;
    RCLCPP_INFO(get_logger(), "[rl_attacker] request %s (active=%s, mode=%s)",
                model.c_str(), active.c_str(), rla.mode.c_str());
  };

  string why;
  bool ok = rlAttackerOpenPlay(why);
  // debounce leaving open play (ball_out / freshness flicker), but not real stoppages
  if (ok) {
    rla.notOkSince = -1.0;
  } else if (rla.notOkSince < 0.0) {
    rla.notOkSince = t;
  }
  const bool hardStop = why.rfind("state ", 0) == 0 || why.rfind("set piece", 0) == 0
                        || why == "penalised" || why == "not auto" || why == "fallen";
  const bool left = !ok && (hardStop || t - rla.notOkSince >= rla.leaveSec);
  if (why != rla.lastWhy) {
    rla.lastWhy = why;
    log->log("rl_attacker/open_play", why);
  }

  if (rla.mode == "kick") {
    if (active == rla.kickModel) rla.kickSeen = true;
    if (rla.kickSeen && active != rla.kickModel) {
      setMode("cooldown", "kick ended");
    } else if (t - rla.modeSince > rla.kickTimeoutSec) {
      setMode("cooldown", "kick timeout");
    } else if (!rla.kickSeen && left) {
      setMode("walk", why);  // play stopped before the kick model took over
    } else if (!rla.kickSeen) {
      request(rla.kickModel);
    }
  } else if (rla.mode == "cooldown") {
    if (t - rla.modeSince > rla.kickCooldownSec) setMode(ok ? "dribble" : "walk", ok ? "cooldown over" : why);
  } else if (rla.mode == "dribble") {
    if (left) {
      setMode("walk", why);
    } else if (active == rla.dribbleModel && rlAttackerKickReady()) {
      setMode("kick", "ball near goal");
      request(rla.kickModel);
    } else if (active != rla.dribbleModel && active != rla.walkModel && active != rla.kickModel) {
      setMode("walk", "taken over by " + active);
    } else if (active == rla.walkModel && t - client->activeModelSinceSec() >= rla.settleSec) {
      request(rla.dribbleModel);
    }
  } else {  // walk
    if (ok && active == rla.walkModel && t - client->activeModelSinceSec() >= rla.settleSec) {
      setMode("dribble", why);
      request(rla.dribbleModel);
    }
  }
  // walk / cooldown: make sure we are not left on one of our RL models
  if ((rla.mode == "walk" || rla.mode == "cooldown") && (active == rla.dribbleModel || active == rla.kickModel)) {
    request(rla.walkModel);
  }
  tree->setEntry<string>("rl_attacker_mode", rla.mode);
}
