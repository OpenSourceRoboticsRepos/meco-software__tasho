import pinocchio as pin
from pinocchio import casadi as cpin
import casadi as cs
import numpy as np


# urdf_filename = "./models/robots/Kinova/Gen3/kortex_description/urdf/JACO3_URDF_V11.urdf"
urdf_filename = "./models/robots/ABB/yumi/yumi.urdf"
model    = pin.buildModelFromUrdf(urdf_filename)
# model = pin.buildSampleModelHumanoidRandom()
print('model name: ' + model.name)

data = model.createData()

cmodel = cpin.Model(model)
cdata = cmodel.createData()

qmax = np.full((model.nq,1),np.pi)
q = pin.randomConfiguration(model,-qmax,qmax)
v = np.random.rand(model.nv)
a = np.random.rand(model.nv)
tau = np.random.rand(model.nv)

cq = cs.SX.sym("q",cmodel.nq,1)
cv = cs.SX.sym("v",cmodel.nv,1)
ca = cs.SX.sym("a",cmodel.nv,1)
ctau = cs.SX.sym("tau",cmodel.nv,1)

# Forward and inverse dynamics
f_rnea = cs.Function("rnea",[cq,cv,ca],[cpin.rnea(cmodel,cdata,cq,cv,ca)],["q","v","a"],["tau"])
print(f_rnea)

tau_ref = pin.rnea(model,data,q,v,a)
tau_dm = f_rnea(q,v,a)
assert max(np.array(cs.fabs(tau_dm - tau_ref))) <= 1e-12, "Error with rnea computation"

f_aba = cs.Function("aba",[cq,cv,ctau],[cpin.aba(cmodel,cdata,cq,cv,ctau)],["q","v","tau"],["a"])
print(f_aba)

a_ref = pin.aba(model,data,q,v,tau)
a_dm = f_aba(q,v,tau)
assert max(np.array(cs.fabs(a_dm - a_ref))) <= 1e-12, "Error with aba computation"

# Derivatives
# cpin.computeABADerivatives(cmodel,cdata,cq,cv,ctau)

pin.rnea(model,data,q,v,tau)

print(data.Minv)
# ddq_dq_sx = cdata.ddq_dq
# ddq_dv_sx = cdata.ddq_dv
# ddq_dtau_sx = cdata.Minv

# f_J_aba = cs.Function("J_aba",[cq,cv,ctau],[cpin.ab(cmodel,cdata,cq,cv,ctau)],["q","v","tau"],["a"])

# cpin.computeRNEADerivatives(cmodel,cdata,cq,cv,ca)

