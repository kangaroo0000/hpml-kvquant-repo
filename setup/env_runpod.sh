# source setup/env_runpod.sh   -- paths + venv for a RunPod shell (see setup_runpod.sh)
export W=${W:-/root/work}
export HF_HOME=$W/hf LL=$W/LongLive/LongLive1.0 SF=$W/Self-Forcing
source $W/venv/bin/activate
# save results to the persistent volume (cp/chmod fail there; tar is fine):
#   tar czf /workspace/hpml-results.tgz results logs
