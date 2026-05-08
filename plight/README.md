# PLight / PRLight Reproduction

Full-fidelity reproduction of the experiments from:

- *Enhancing Traffic Signal Control through Model-based Reinforcement Learning and Policy Reuse* (arXiv:2503.08728)

## Structure

- `data/`: roadnets, flow files, and CityFlow config files
- `src/envs/`: CityFlow multi-intersection environment wrapper
- `src/agents/`: PLight, PRLight, and baseline agents
- `src/scripts/`: data prep, training, evaluation, and orchestration scripts
- `logs/`: per-run logs/checkpoints
- `results/`: aggregated tables/figures

## Quick start

1. Prepare datasets:
   - `python -m src.scripts.prepare_data`
2. Pretrain source PLight models:
   - `python -m src.scripts.pretrain_plight`
3. Run full benchmark:
   - `bash src/scripts/run_all.sh`
4. Aggregate results:
   - `python -m src.scripts.collect_metrics`

## Notes

- New York uses the public 196-intersection benchmark (`28x7`) because the paper describes a 196-node New York network and the public benchmark provides this exact scale.
- Synthetic Jinan/Hangzhou flow files are generated from Table 2 settings.
