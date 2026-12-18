# Floor-plan retrieval and graph-extraction FYP

This repository keeps buyer-query retrieval (`retrieval_app/`) separate from the
image → parser → SVG → graph inspector (`floorplan_app/`).  For the CubiCasa5K/EGTR
extension, read [the validation specification](CUBICASA_EGTR_VALIDATION_SPEC.md):
source SVG produces targets, while CNN/VLM graphs are predictions to evaluate.

To train or evaluate the image → graph LoRA, start with [QUICKSTART.md](QUICKSTART.md).
Current experiments: [ROUND1_TRAINING_PLAN.md](ROUND1_TRAINING_PLAN.md).

The full corpus remains on SOC storage. See [SOC_CLUSTER_TRAINING_GUIDE.md](SOC_CLUSTER_TRAINING_GUIDE.md).

Current priority: [25-plan graph/QA benchmark and checklist](GRAPH_QA_BENCHMARK_PLAN.md).
Start manual raster annotation with the [React UI](review_react/README.md).
