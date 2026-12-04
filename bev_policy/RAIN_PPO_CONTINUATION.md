# Continue the DAgger-initialized PPO checkpoint on heavy rain

The starting checkpoint is `checkpoints/ppo_from_modelB_dagger_v1.zip`. It is
the 20,480-step PPO model initialized from Model B's DAgger policy. It was
trained on the seven clear/fog/rain conditions at traffic density 0.05.

The continuation script resumes the PPO weights and optimizer state, restores
the frozen DAgger action anchor, and samples only the requested weather during
the additional training. It writes a new checkpoint and leaves the starting
checkpoint untouched. `--timesteps` means additional steps.

## Heavy-rain continuation (rain intensity 1.0)

From the repository root in PowerShell:

```powershell
& .\venv\Scripts\python.exe -m bev_policy.continue_dagger_ppo `
  --resume-checkpoint .\bev_policy\checkpoints\ppo_from_modelB_dagger_v1.zip `
  --weather rain --level 1.0 --timesteps 10000 `
  --traffic-density 0.05 --max-steps 600 `
  --output .\bev_policy\checkpoints\ppo_from_modelB_dagger_rain1_continued
```

The script uses the checkpoint's training-time `VisibilitySensor` estimator
and verifies the DAgger and estimator hashes. Do not replace it with the v4
estimator for this continuation: the source PPO checkpoint was trained using
the `VisibilitySensor` weights. A different estimator changes the caution
input distribution.

The result is a rain-1.0-specialized continuation, not a general-weather
checkpoint. Evaluate it on held-out rain seeds and retain the original PPO
checkpoint as the baseline when reporting its effect.
