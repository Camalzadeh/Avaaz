# GPU server workflow

The course provides one shared GPU server per group of teams. Avaaz runs as **team11**.
Access details (WireGuard config, JupyterLab address and token) are private to the team
and must never be committed to this repository.

## Connecting

1. Import the team WireGuard config and activate the tunnel.
2. Open the team JupyterLab address from the access file.
3. Open a terminal: File > New > Terminal.

The team folder is `/data/teams/team11` (180 GB soft limit, **not backed up**).

## First-time setup (once per team)

```bash
cd /data/teams/team11
git clone https://github.com/Camalzadeh/Avaaz.git
cd Avaaz
pip install -r requirements-torch.txt
pip install -r requirements.txt
kaggle datasets download -d aykhannazimzada/azsl-dataset -p data/raw --unzip
```

Dataset extraction and other heavy preprocessing should also run as a job, because the
notebook kernel is killed above 6 GB of RAM.

## Daily workflow

```bash
cd /data/teams/team11/Avaaz
git pull
sbatch slurm/run.sh <script.py> [args]
squeue --me
```

Code is written locally and reaches the server only through GitHub. Results that matter
(metrics, configs, figures) are copied into `runs/` and pushed, because the server is not backed up
and closes after the course.

The server is reachable only through the team VPN, so it cannot host the demo; the demo runs on
GitHub Pages. The VPN config and the JupyterLab token stay with the team and are never added to
GitHub, including Actions secrets.

## Limits (whole team together)

| | |
|---|---|
| Fast slice `2g.20gb` | 1 at a time |
| Debug slice `1g.20gb` | 1 at a time, keep jobs under 30 min |
| Jobs submitted | 8 (running plus waiting) |
| Longest job | 8 hours |
| GPU-time budget | 145 hours of fast-slice time |
| CPU / RAM per job | 4 CPUs, 16 GB by default; up to 8 CPUs, 32 GB |
| Notebook | 6 GB RAM, 1 CPU, no GPU |

The queue is fair-share: the team with less recent GPU use goes first.
Only actual run time is charged, so set `--time` close to what the job needs.

## Team rules

- Announce in the team chat before submitting a fast-slice job; only one runs at a time.
- Training scripts save checkpoints regularly and can resume, because jobs stop at their time limit.
- Copy final metrics and figures into `runs/` and push them; the server is not backed up.
- Cancel jobs that are no longer needed with `scancel JOBID`.
- Use the GPU only through Slurm, and never touch other teams' files or slices.

## Useful commands

| Command | Shows |
|---|---|
| `squeue --me` | team jobs, running and waiting |
| `scontrol show job JOBID` | job details and waiting reason |
| `sacct -X -S 2026-11-23` | finished jobs with state and run time |
| `tail -f logs/NAME-JOBID.out` | live job log |
| `scancel JOBID` | cancel a job |
| `du -sh ~` | team disk usage |

PyTorch must come from the CUDA 12.8 index (`requirements-torch.txt`).
The default `pip install torch` fails on this server with "driver too old".

### MediaPipe and landmark jobs

If MediaPipe cannot load `libGLESv2.so.2` on the Linux server, install the
libraries under your home directory without admin access:

```bash
mkdir -p ~/gles && cd ~/gles
apt-get download libgles2 libglvnd0 libegl1
for f in *.deb; do dpkg -x "$f" root; done
export LD_LIBRARY_PATH="$HOME/gles/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

From the repository root, submit `sbatch slurm/landmarks.sh`. The script sets
the library path, starts at most six extraction workers, and merges their
reports only if all workers succeed. Submit the same command again to resume
after an interruption. Set `AVAAZ_LANDMARK_SHARDS` to an integer from 1 to 6 for
a smaller run. Avoid concurrent full landmark jobs writing to the same paths.
