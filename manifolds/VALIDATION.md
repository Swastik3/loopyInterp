# Validation record

Validated on 2026-10-28 with Python 3.11 and the exact direct requirements in
`requirements.txt`. `pip check` reported no broken requirements.

## Automated offline suite

```bash
python -m unittest discover -s tests -v
```

The offline suite covers wrapping and offset edge cases, atomic result writes,
newline probabilities, held-out fitting, complete analysis outputs, residual hooks,
and projection interventions. No pretrained weights are needed by these tests.

The analysis integration fixture embeds a known nonlinear count curve in rotated
subspaces across three loops and eight source documents. Its probes recover an
explicit count coordinate on held-out documents. Perturbing only the held-out
activations leaves every fitted count basis, count mean, and shared PCA unchanged.
These are correctness fixtures, not evidence about pretrained model geometry.

## Pinned upstream integration checks

The source files and tokenizers were fetched at Ouro revision
`574fa66cb8bf5abdc979642d01cf2b79b16bfab1` and Huginn revision
`bb6621b65e90b6a4b9b29ef88dc83866d450470c`, without pretrained weights. Both upstream classes
were instantiated with hidden size 32, two shared blocks, and three loops:

- Ouro: one input passed through its complete shared stack three times;
- Huginn: one prelude block, two core blocks, and one coda block.

For each model, validation established:

1. Observational hooks preserve every output logit exactly.
2. Exactly one state is captured per complete loop, with the expected shape.
3. The first two loop states in a three-loop pass exactly equal a two-loop pass
   initialized with the same seed.
4. The real tokenizer and tiny model complete collection, held-out analysis,
   PNG/JSON generation, and count/random-subspace intervention on sixteen wrapped
   examples drawn from eight documents.
5. Tiny safetensors checkpoints saved with the upstream custom code load through
   the production local-only loader and reproduce every logit exactly.

The tiny integration models were randomly initialized. Their outputs validate
interfaces and execution, not the behavior of the released pretrained models.

## Limits

Full pretrained-weight inference was not run. The validation GPU has 8 GB, which
does not provide enough headroom for full Huginn inference. Run the documented
experiment on appropriate hardware and inspect behavioral metrics before making
claims about counting or manifolds.

Bash was unavailable in the validation environment, so shell execution was not
tested. Both wrappers were reviewed for argument quoting, working-directory
handling, failure propagation, and LF line endings. Their Python entry points
were tested directly. Windows/OneDrive occasionally held an output file briefly;
atomic replacement now retries those sharing locks for a bounded interval and
propagates persistent errors.
