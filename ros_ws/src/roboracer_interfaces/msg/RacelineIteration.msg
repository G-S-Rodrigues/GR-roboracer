# One optimizer iteration of the raceline live view, for plotting.
#
# Published by roboracer_bringup's raceline relay from the live-view JSONL.
# A field that does not apply to the stage, or that the optimizer reported as
# NaN/inf (null in the JSONL), is NaN: Foxglove Plot skips NaN.
std_msgs/Header header
string stage            # mincurv_pass<k>, mintime_seed or mintime
uint32 iter             # the optimizer's own counter within the stage (min-curv from 1, min-time from 0)
float64 objective       # solver objective; NaN when not reported
float64 lap_time        # s, of the iterate; NaN when not reported
float64 max_violation   # constraint violation; NaN when not reported
float64 curv_error_max  # 1/m, largest curvature error; NaN when not reported
float64 dt_iter         # s of wall time since the previous iteration
