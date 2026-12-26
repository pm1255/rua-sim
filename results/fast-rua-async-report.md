# Fast-RUA 4090 profiling

The real tool-call loop on LIBERO task 0 took 26.861 s across four decisions. Model generation consumed 26.082 s, preprocessing 0.212 s, and tool plus environment execution 0.550 s. The measured shares were 97.10%, 0.79%, and 2.05%.

Input context grew from 8,292 to 10,228 tokens. Generation times were 5.55, 6.10, 7.65, and 6.79 s. The environment executed 33 control steps, which expanded to 825 physics substeps. Physics time was 0.096 s, controller time 0.202 s, rendering 0.035 s, and measured sim.forward time 0.164 s.

Batching two identical visual requests reduced generation from 9.56 s when run sequentially to 5.71 s as one batch. This is 1.67x aggregate throughput and 2.86 s per sample for batch size two.

A same-process thread overlap test was slower. Sequential model plus environment was 5.42 s, while thread overlap was 6.84 s, or 0.79x. CPU environment work contended with model execution and the environment also became slower. The recommended design is a persistent CPU environment-worker pool, a separate GPU policy service, and dynamic microbatching across environments. Full-shadow MuJoCo simulation should not be the default predictor.
