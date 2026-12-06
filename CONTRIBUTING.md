# Contributing

Thanks for taking a look. The most useful contributions right now:

1. **Recordings from a real SO-101.** Run `so101-sim2real plan`, play it on your
   arm (with `so101-sim2real record` or your own script), and open an issue with
   the CSV attached. Say which servo gains you used (LeRobot sets P=16, D=32 by
   default) and the supply voltage.
2. **Reports on whether calibration helps.** If you train a policy in simulation,
   does it behave more like the real arm with a calibrated model?
3. **Bug reports** for anything that crashes or gives odd fits. Please include the
   command you ran and its output.

## Development

```bash
git clone https://github.com/jw01234/so101-sim2real
cd so101-sim2real
pip install -e ".[dev]"
pytest
```

Tests run in a few seconds and need no hardware. Please add a test with any
change to the fitting or simulation code, and keep pull requests focused on one
thing.
