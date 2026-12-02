#!/bin/bash
# relaunch.sh — start or restart the fleet with this recipe's settings (launch/settings.sh): the launcher of
# ../sglang with the SM121 megakernel suite (MEGAKERNEL=nvfp4,mxfp8,router,roce_ar,glue,markov_i8,draft_kv),
# gated transient system-prompt reinforcement (SYSTEM_REINFORCE=user), NVFP4 KV cache and pre-sharded weights.
# Stops a running fleet first, waits for /health and arms the watchdog.
#   launch/relaunch.sh                                                        this recipe (full 7-part suite)
#   MEGAKERNEL=nvfp4,mxfp8,router,roce_ar,glue,markov,draft_kv launch/relaunch.sh   exact BF16 Markov fold weights
#   MEGAKERNEL= launch/relaunch.sh                                            the same stack without megakernels
#   KV_NVFP4= launch/relaunch.sh                                              the same stack with FP8 KV cache (793K pool)
# MIT License, Copyright (c) 2026 Aiden Le.
. "$(cd "$(dirname "$0")" && pwd)/settings.sh"
exec bash "$BASE_DIR/launch/relaunch-inkling2.sh" "$@"
