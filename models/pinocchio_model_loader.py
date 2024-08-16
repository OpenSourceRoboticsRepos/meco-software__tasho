import pinocchio as pin
import pinocchio.casadi as cpin 
import casadi as cs
import numpy as np
import hppfcl as fcl

urdf_filename = "/home/ajay/Desktop/robot-models-meco/robotsmeco/robots/Hanwa/hcr12a/hanwha.urdf"

def frame2transformation(frame):
    
    T = cs.SX.eye(4)
    T[:3, :3] = frame.rotation
    T[:3, 3] = frame.translation

    return T

model = pin.buildModelFromUrdf(urdf_filename)
data = model.createData()

cmodel = cpin.Model(model)
cdata = cmodel.createData()

cq = cs.SX.sym("q", model.nq)

# cpin.computeAllTerms(cmodel, cdata, cq)
cpin.framesForwardKinematics(cmodel, cdata, cq)

fk_frames = []
frame_names = []

# collect the transformation and names of all frames
for frame_id in range(model.nframes):
    frame = model.frames[frame_id]
    fk_frames.append(frame2transformation(cdata.oMf[frame_id]))
    frame_names.append(frame.name)

# create a function that computes the forward kinematics of all frames
fk_fun = cs.Function("fk_fun", [cq], fk_frames, ["q"], frame_names)

# save the function to a file
fk_fun.save("hcr12a_fk.casadi")

# compute dynamics
tau = cs.SX.sym("tau", model.nv)
qdot = cs.SX.sym("qdot", model.nv)
cpin.computeAllTerms(cmodel, cdata, cq, qdot)

qdd = cpin.aba(cmodel, cdata, cq, qdot, tau)
a = 1

