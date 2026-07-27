"""Deterministic CPU smoke for the non-graph GRU baseline."""
from __future__ import annotations
import json
import torch
from experiments_lab.pretest.generators.topology_g1 import (
    TopologyG1Config, EmissionOrderPolicy, IngestOrderPolicy, generate_topology,
)
from experiments_lab.pretest.generators.linear_gaussian_g1 import LinearGaussianG1Config, generate_linear_gaussian
from experiments_lab.pretest.replay import build_replay_events, replay_events
from experiments_lab.pretest.oracle import compute_replay_revisions
from experiments_lab.pretest.training import (
    GRUTrainingConfig, build_gru_training_sequence, initialize_gru_baseline,
    fit_gru_tiny, evaluate_gru_trace,
)
from experiments_lab.pretest.models import GRUBaselineConfig, run_gru_baseline
from experiments_lab.pretest.evaluation import evaluate_final_state_convergence

MASTER_SEED = 271828
def build_gru_diagnostic_case():
    topology_config = TopologyG1Config(1, 8, 2, 1, 1, EmissionOrderPolicy.TOPOLOGICAL, IngestOrderPolicy.TOPOLOGICAL)
    process_config = LinearGaussianG1Config(1, 2, .4, .2, .7, .3, 1., 1., .5, 1.2, .25)
    topology = generate_topology(topology_config, MASTER_SEED)
    sample = generate_linear_gaussian(topology, process_config, MASTER_SEED)
    topological = tuple(n.node_id for n in sorted(topology.nodes, key=lambda n:n.topological_rank))
    reverse = tuple(reversed(topological))
    top = replay_events(build_replay_events(topology, sample, topological))
    rev = replay_events(build_replay_events(topology, sample, reverse))
    top_oracle = compute_replay_revisions(top, topology, process_config)
    rev_oracle = compute_replay_revisions(rev, topology, process_config)
    return topology, sample, top, rev, top_oracle, rev_oracle, build_gru_training_sequence(top, top_oracle)
def _path(trace, evaluation):
    return {"replay_trace_id":trace.trace_id,"final_mean_rmse":evaluation.final_state_rmse,"final_covariance_rmse":evaluation.final_covariance_rmse,"final_covariance_mae":evaluation.final_covariance_mae,"mean_revision_rmse":evaluation.mean_revision_rmse,"maximum_revision_rmse":evaluation.maximum_revision_rmse,"evaluated_revision_step_count":evaluation.revision_step_count,"total_step_count":evaluation.step_count}
def build_gru_smoke_payload():
    topology,sample,top,rev,top_oracle,rev_oracle,sequence=build_gru_diagnostic_case()
    model_config=GRUBaselineConfig()
    train_config=GRUTrainingConfig(epochs=200,learning_rate=.02,gradient_clip_norm=1.)
    model=initialize_gru_baseline(model_config,master_seed=MASTER_SEED)
    pre=evaluate_gru_trace(run_gru_baseline(model,top),top_oracle)
    result=fit_gru_tiny(model,(sequence,),master_seed=MASTER_SEED,config=train_config)
    top_eval=evaluate_gru_trace(run_gru_baseline(model,top),top_oracle)
    rev_eval=evaluate_gru_trace(run_gru_baseline(model,rev),rev_oracle)
    paths=evaluate_final_state_convergence({"topological":run_gru_baseline(model,top).states[-1],"reverse":run_gru_baseline(model,rev).states[-1]})
    pair=paths.pairwise[0]
    return {"metadata":{"master_seed":MASTER_SEED,"repetition_index":0,"torch_version":torch.__version__,"device":"cpu","topology_id":topology.topology_id,"sample_id":sample.sample_id,"node_count":len(topology.nodes),"edge_count":len(topology.edges),"latent_dimension":2,"model_config":model_config.__dict__ if hasattr(model_config,"__dict__") else {n:getattr(model_config,n) for n in model_config.__dataclass_fields__},"training_config":{n:getattr(train_config,n) for n in train_config.__dataclass_fields__}},"training":{"pre_training_final_mean_rmse":pre.final_state_rmse,"post_training_final_mean_rmse":top_eval.final_state_rmse,"initial_total_loss":result.initial_total,"final_total_loss":result.final_total,"loss_reduction_ratio":result.final_total/result.initial_total,"epoch_count":len(result.epoch_losses),"first_five_epoch_losses":list(result.epoch_losses[:5]),"last_five_epoch_losses":list(result.epoch_losses[-5:]),"training_result_id":result.result_id,"model_digest":result.model_digest},"topological_path":_path(top,top_eval),"reverse_path":_path(rev,rev_eval),"cross_path":{"final_pairwise_mean_rmse":pair.mean_state_rmse,"final_pairwise_covariance_rmse":pair.covariance_rmse,"maximum_final_mean_rmse":paths.maximum_pairwise_mean_rmse,"maximum_final_covariance_rmse":paths.maximum_pairwise_covariance_rmse,"mean_predictions_differ":pair.mean_state_rmse>1e-12},"safety":{"device":"cpu","gpu_used":False,"device_autodetection_used":False,"graph_features_used":False,"latent_truth_used_for_training":False,"oracle_used_only_as_target":True,"future_information_used":False}}
def main(): print(json.dumps(build_gru_smoke_payload(),sort_keys=True,separators=(",",":"),allow_nan=False))
if __name__=="__main__":main()
