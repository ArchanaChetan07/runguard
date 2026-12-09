---
name: Reproduction report
about: You followed docs/independent_reproduction.md. Report what happened, pass or fail.
title: "Reproduction report: <OS>, <CPU/GPU>, <pass / fail>"
labels: reproduction
---

**Release:** v0.1.1 (`git describe --tags`: )

**Platform**
- OS:
- Python:
- PyTorch:
- CPU / GPU:

**Stage status** (`python scripts/reproduce.py --summary runs/kit`)

```
paste here
```

**Comparison** (`python scripts/reproduce.py --compare runs/kit results/v0.1.0/windows-t1000`)

```
paste here
```

**Audit log checks** (step 6: `verify`, `replay`, and `verify` on the tampered copy)

```
paste here
```

**Where the guide was wrong, unclear, or needed something it does not say**

-

**Time taken:**

**Anything else**

<!-- Logs and manifests record your host name and paths: read them before attaching. -->
