"""Feedback-driven left-arm GRASP adapter. No automatic device initialization or ownership."""
from dataclasses import dataclass
import math
import time
import numpy as np

from training.g1_preview import ARM
from training.put_guard import sdk_state

JOINTS = (*ARM, "left_gripper_joint1")
PROMPT = "Grasp the blue cow with the left hand."


class Interlock(RuntimeError):
    pass


def check(ok, reason):
    if not ok:
        raise Interlock(reason)


@dataclass(frozen=True)
class Limits:
    # Supplied by the site for a physical run. There is no hardware default.
    age_s: float
    gap_s: float
    arm_rad_s: float
    tracking_rad: float
    width_m_s: float
    tracking_m: float
    effort: float
    calibration: tuple   # measured (native target, SDK metres) knots

    def __post_init__(self):
        check(all(math.isfinite(v) and v > 0 for v in
                  (self.age_s,self.gap_s,self.arm_rad_s,self.tracking_rad,self.width_m_s,
                   self.tracking_m,self.effort)), "Invalid limits")
        check(self.age_s <= .65 and self.gap_s <= .65 and self.width_m_s <= .2 and
              self.effort <= 100, "Outside SDK or observation bounds")
        knots = np.asarray(self.calibration,dtype=float)
        check(knots.ndim == 2 and knots.shape[1]==2 and len(knots)>=2 and
              np.isfinite(knots).all() and (np.diff(knots,axis=0)>0).all() and
              knots[0,0]==0 and knots[-1,0]==100 and 0<=knots[0,1]<knots[-1,1]<=.12,
              "Invalid target-to-width calibration")

    def width(self, raw):
        check(math.isfinite(raw) and 0 <= raw <= 100, "Raw gripper target outside [0,100]")
        return float(np.interp(raw,*np.asarray(self.calibration,dtype=float).T))


@dataclass(frozen=True)
class Target:
    frame: int
    clock_ns: int
    joint_ns: int
    arrival: float
    measured: tuple
    positions: tuple
    raw_peak: float


def encode(target, limits, command_type):
    """Construct exactly eight Galbot SDK JointCommands in native order, radians/metres."""
    v=np.asarray(target.positions,dtype=float)
    check(v.shape==(8,) and np.isfinite(v).all() and 0<=v[-1]<=.12,"Invalid SDK positions")
    packet=[]
    for i,value in enumerate(v):
        cmd=command_type()
        cmd.position=float(value)
        if i==7:
            cmd.velocity=limits.width_m_s
            cmd.effort=limits.effort
        packet.append(cmd)
    check(np.allclose([x.position for x in packet],v,atol=1e-7,rtol=0),"SDK packet round trip")
    return packet


def valid_state(frame):
    check(frame["device"]=="G1" and type(frame["frame"]) is int and frame["frame"]>0,"Source mismatch")
    times=tuple(frame["clock"][k] for k in ("base","left","right"))+(frame["joint_ns"],)
    check(all(type(t) is int and t>0 for t in times),"Invalid hardware clock")
    check(max(abs(t-times[0]) for t in times[1:3])<=20_000_000 and
          abs(times[3]-times[0])<=12_000_000,"Unsynchronized feedback")
    q=np.asarray(frame["state"],dtype=float)
    sdk_state(q)
    check(np.allclose(q,[frame["pose"][k] for k in JOINTS],atol=1e-7,rtol=0),"Pose mismatch")
    return times,q


class Controller:
    """One bounded point per fresh observation. No open-loop chunk replay."""
    def __init__(self, geometry, limits, clock=time.monotonic):
        self.geometry,self.limits,self.clock=geometry,limits,clock
        self.vmax=np.minimum(limits.arm_rad_s,.9*np.array([geometry.speed[k] for k in ARM]))
        check((self.vmax>0).all() and np.isfinite(self.vmax).all(),"Invalid URDF speeds")
        self.prev=None
        self.sent=None
        self.times=None
        self.used=False

    def fresh(self, frame):
        now=self.clock()
        check(0<=now-frame["arrival"]<=self.limits.age_s,"Stale or future observation")
        if self.sent is not None:
            check(0<now-self.sent<=self.limits.gap_s,"Control heartbeat lost")
        return now

    def plan(self,frame,actions):
        times,q=valid_state(frame)
        now=self.fresh(frame)
        dt=1/30
        lim=self.limits
        if self.prev is not None:
            check(frame["frame"]>self.prev.frame and frame["arrival"]>self.prev.arrival and
                  all(a>b for a,b in zip(times,self.times,strict=True)),"Repeated or reordered observation")
            check(frame["arrival"]-self.prev.arrival<=lim.gap_s and
                  max(a-b for a,b in zip(times,self.times,strict=True))<=lim.gap_s*1e9,
                  "Observation gap")
            dt=min(dt,now-self.sent,(times[3]-self.prev.joint_ns)*1e-9)
            tracking=abs(np.asarray(self.prev.positions)-q)
            check(tracking[:7].max()<=lim.tracking_rad and tracking[7]<=lim.tracking_m,"Tracking divergence")
        y=np.asarray(actions,dtype=float)
        check(y.shape==(50,8) and np.isfinite(y).all(),"Invalid model prediction")
        width=lim.width(y[0,7])
        change=y[0,:7]-q[:7]
        scale=max(1.,float(np.max(abs(change)/(dt*self.vmax))))
        arm=q[:7]+change/scale
        grip=q[7]+np.clip(width-q[7],-dt*lim.width_m_s,dt*lim.width_m_s)
        goal=np.append(arm,grip)
        if self.prev is not None:
            cap=np.append(self.vmax,lim.width_m_s)*dt
            prev=np.asarray(self.prev.positions)
            lo=np.maximum(q-cap,prev-cap)
            hi=np.minimum(q+cap,prev+cap)
            check((lo<=hi).all(),"No common bounded update")
            goal=np.clip(goal,lo,hi)
        sim=self.geometry.check(frame["pose"],np.array([goal[:7]]))
        check(not sim.get("missing") and not sim["contacts"] and not sim["angles"] and
              not sim["speed"],"Kinematics rejected")
        return Target(frame["frame"],times[0],times[-1],frame["arrival"],tuple(q),tuple(goal),
                      float(abs(change).max()*30))

    def run(self, receive, infer, port, *, cycles, duration_s, cancelled, log):
        """Bounded synchronous outer loop. Host must supervise stalls independently."""
        check(not self.used and type(cycles) is int and 0<cycles<=2400 and
              0<duration_s<=180,"Invalid run or restart")
        check(getattr(port,"limits",self.limits)==self.limits,"Inconsistent limits")
        self.used=True
        end=self.clock()+duration_s
        def active():
            check(not cancelled() and self.clock()<end,"Stopped or expired")
        try:
            for _ in range(cycles):
                active()
                latest=end if self.sent is None else min(end,self.sent+self.limits.gap_s)
                frame,images=receive(latest)
                active()
                times,_=valid_state(frame)
                if self.sent is not None and isinstance(port,GalbotPort):
                    check(frame["arrival"]>self.sent and min(times)>port.last_ns,
                          "Feedback predates the previous command")
                self.fresh(frame)
                actions=infer(frame,images)
                target=self.plan(frame,actions)
                packet=encode(target,self.limits,port.command_type)
                active()
                self.fresh(frame)
                deadline=min(end,target.arrival+self.limits.age_s,
                             end if self.sent is None else self.sent+self.limits.gap_s)
                port.submit(target,packet,deadline)
                self.sent=self.clock()
                check(self.sent<deadline and not cancelled(),"Late acknowledgement or cancellation")
                self.prev=target
                self.times=times
                log(target,actions,self.sent)
        finally:
            port.stop()


class GalbotPort:
    """For an already commissioned host. Never acquires, switches or resets a controller.

    The host supplies an exclusive, watchdog-supervised SDK session, a per-point
    permit and its validated stop-and-confirm function. No web or file trigger.
    """
    def __init__(self,robot,limits,permit,stop_and_confirm):
        from galbot_sdk.g1 import JointCommand,ControlStatus
        self.command_type=JointCommand
        self.success=ControlStatus.SUCCESS
        self.robot=robot
        self.limits=limits
        self.permit=permit
        self.stop_and_confirm=stop_and_confirm
        self.closed=False
        self.last_ns=0
        check(callable(permit) and callable(stop_and_confirm),"Missing supervision")
        check(robot.get_device_information()["model"]=="G1","Device mismatch")
        names=[n for group in ("left_arm","left_gripper") for n in robot.get_joint_names(True,[group])]
        check(tuple(names)==JOINTS,"SDK order mismatch")

    def submit(self,target,packet,deadline):
        check(not self.closed and target.joint_ns>self.last_ns,"Closed or stale command")
        check(time.monotonic()<deadline,"Command expired")
        states=self.robot.get_joint_states(["left_arm","left_gripper"],[])
        current={x.joint_name:x for x in states}
        stamps=[int(current[k].timestamp_ns) for k in JOINTS]
        check(min(stamps)>=target.joint_ns and max(stamps)-min(stamps)<=1_000_000 and
              max(stamps)-target.joint_ns<=self.limits.age_s*1e9,"Stale SDK feedback")
        q=np.asarray([current[k].position for k in JOINTS])
        sdk_state(q)
        diff=abs(q-np.asarray(target.measured))
        check(diff[:7].max()<=self.limits.tracking_rad and diff[7]<=self.limits.tracking_m,
              "Robot moved during prediction")
        check(len(packet)==8 and np.allclose([v.position for v in packet],target.positions,rtol=0,atol=1e-7)
              and abs(packet[7].velocity-self.limits.width_m_s)<1e-7
              and abs(packet[7].effort-self.limits.effort)<1e-6,"Invalid SDK packet")
        check(self.permit(target,tuple(q)) is True,"Site permission unavailable")
        check(time.monotonic()<deadline,"Expired before SDK write")
        self.last_ns=max(stamps)
        status=self.robot.set_joint_commands(packet,joint_names=list(JOINTS),time_from_start_s=0.)
        check(status==self.success,"SDK refused command: "+str(status))

    def stop(self):
        self.closed=True
        check(self.stop_and_confirm() is True,"Stop unconfirmed")
