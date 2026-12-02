import os, sys, glob, tqdm, pickle
import argparse
import numpy as np
import random, time

from scipy.spatial import cKDTree

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ""
    )
)
import torch, gc
import json, shutil, yaml
import MinkowskiEngine as ME
from MinkowskiEngine.utils import sparse_quantize
import torch.nn as nn
import torch.optim as optim
from AGPO.core import sq_model_v3 as mdoel
from AGPO.spflownet_github.predictor import load_spflownet, predict_flow
from AGPO.utils.pesudo_label_generator_r75 import (
    PesudoLabelGenerator_v1_8_ot_rev_o as PesudoLabelGenerator,
)
from AGPO.utils.pesudo_label_generator import (
    PesudoLabelGenerator_f as PesudoLabelGenerator_f,
)
from AGPO.dataset import semanticKITTI_mutli_frame_v8_100f_train as data
from AGPO.dataset import semanticKITTI_mutli_frame_v8_100f_rev as data_lseq
from AGPO.utils import np_ioueval

torch.multiprocessing.set_sharing_strategy("file_descriptor")
_parser = argparse.ArgumentParser(description="AGPO training")
_parser.add_argument(
    "--config",
    default="",
    help="Path to the YAML config; defaults to train_temp_AGPO.yaml next to this script",
)
_cli, _ = _parser.parse_known_args()
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _cli.config:
    _cfg_path = os.path.abspath(_cli.config)
else:
    _cfg_path = os.path.join(
        _script_dir,
        "{}.yaml".format(os.path.basename(__file__).split(".")[0]),
    )
if not os.path.isfile(_cfg_path):
    raise FileNotFoundError("config yaml not found: {}".format(_cfg_path))
config_yaml = yaml.safe_load(open(_cfg_path, "r", encoding="utf-8"))

_env_vars = {"DATA_ROOT": os.environ.get("DATA_ROOT", ""), "WORK_ROOT": os.environ.get("WORK_ROOT", "")}
for _k, _v in list(config_yaml.items()):
    if isinstance(_v, str) and "${" in _v:
        for _name, _val in _env_vars.items():
            _v = _v.replace("${" + _name + "}", _val)
        config_yaml[_k] = _v

print("[config] yaml={}".format(_cfg_path))

GRAPH_MODE = str(config_yaml.get("graph_mode", "sg_cg")).strip()
if GRAPH_MODE != "sg_cg":
    raise ValueError("graph_mode must be sg_cg, got {}".format(GRAPH_MODE))

GCN_FREEZE = bool(config_yaml.get("gcn_freeze", True))
os.environ["AGPO_FREEZE_GCN"] = "1" if GCN_FREEZE else "0"
HSAG_SEED_ANCHOR = float(config_yaml.get("hsag_seed_anchor", 0.95))
HSAG_SOURCE_THRESHOLD = float(config_yaml.get("hsag_source_threshold", 0.20))
HSAG_SOURCE_SMOOTH = float(config_yaml.get("hsag_source_smooth", 2.0))
HSAG_POSITIVE_RESIDUAL = bool(config_yaml.get("hsag_positive_residual", True))
HSAG_BETA_RELAX = float(config_yaml.get("hsag_beta_relax", 0.40))
HSAG_BETA_SCALE = float(config_yaml.get("hsag_beta_scale", 32.0))
HSAG_SEED_MODE = str(config_yaml.get("hsag_seed_mode", "soft")).strip().lower()
HSAG_UPDATE_MODE = str(config_yaml.get("hsag_update_mode", "eq7")).strip().lower()
HSAG_CLG_FIRST = bool(config_yaml.get("hsag_clg_first", True))
HSAG_PROTOTYPE_ENABLED = bool(config_yaml.get("hsag_prototype_enabled", True))
HSAG_PROTOTYPE_WEIGHT = float(config_yaml.get("hsag_prototype_weight", 0.20))
HSAG_PROTOTYPE_TEMPERATURE = float(config_yaml.get("hsag_prototype_temperature", 0.20))
SCENE_FLOW_ENABLED = bool(config_yaml.get("scene_flow_enabled", True))

SCENE_FLOW_OFFLINE_DIR = str(config_yaml.get("scene_flow_offline_dir", "") or "").strip()
SCENE_FLOW_OFFLINE_ONLY = bool(config_yaml.get("scene_flow_offline_only", False))
SCENE_FLOW_OFFLINE_SAVE_MISS = bool(config_yaml.get("scene_flow_offline_save_miss", False))
from collections import OrderedDict as _OrderedDict
_SCENE_FLOW_CACHE = _OrderedDict()
_SCENE_FLOW_CACHE_MAX = int(config_yaml.get("scene_flow_cache_max", 8192))
_SCENE_FLOW_OFFLINE_STATS = {"hit": 0, "miss": 0, "online": 0, "save": 0}

def _scene_flow_offline_path(seq, curr, prev):
    if not SCENE_FLOW_OFFLINE_DIR:
        return None
    return os.path.join(
        SCENE_FLOW_OFFLINE_DIR,
        str(seq),
        "{}__{}.pt".format(str(curr), str(prev)),
    )

def _load_scene_flow_offline(seq, curr, prev, n0_expected=None):
    """Load cached flow for (curr, prev). Returns tensor [N,3] or None."""
    key = (str(seq), str(curr), str(prev))
    if key in _SCENE_FLOW_CACHE:
        _SCENE_FLOW_CACHE.move_to_end(key)
        flow = _SCENE_FLOW_CACHE[key]
        _SCENE_FLOW_OFFLINE_STATS["hit"] += 1
        return flow
    path = _scene_flow_offline_path(seq, curr, prev)
    if path is None or not os.path.isfile(path):
        _SCENE_FLOW_OFFLINE_STATS["miss"] += 1
        return None
    try:
        payload = torch.load(path, map_location="cpu")
        flow = payload["flow"] if isinstance(payload, dict) else payload
        if hasattr(flow, "detach"):
            flow = flow.detach()
        flow = torch.as_tensor(flow, dtype=torch.float32)
        if flow.dim() == 3:
            flow = flow.reshape(-1, 3)
        elif flow.dim() != 2 or flow.shape[-1] != 3:
            flow = flow.reshape(-1, 3)
        if n0_expected is not None and int(flow.shape[0]) != int(n0_expected):
            _SCENE_FLOW_OFFLINE_STATS["miss"] += 1
            return None
        _SCENE_FLOW_CACHE[key] = flow
        while len(_SCENE_FLOW_CACHE) > _SCENE_FLOW_CACHE_MAX:
            _SCENE_FLOW_CACHE.popitem(last=False)
        _SCENE_FLOW_OFFLINE_STATS["hit"] += 1
        return flow
    except Exception as e:
        print("[scene-flow-offline] load failed {}: {}".format(path, e), flush=True)
        _SCENE_FLOW_OFFLINE_STATS["miss"] += 1
        return None

def _save_scene_flow_offline(seq, curr, prev, flow):
    path = _scene_flow_offline_path(seq, curr, prev)
    if path is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "flow": flow.detach().to("cpu") if hasattr(flow, "detach") else flow,
        "n0": int(flow.shape[0]),
        "seq": str(seq),
        "curr": str(curr),
        "prev": str(prev),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    _SCENE_FLOW_OFFLINE_STATS["save"] += 1

def _resolve_pred_flows(model_flow, ori_coords, al_sur_sv_coords, seq, curr, prev):
    """Prefer offline cache; optionally fall back to online SPFlowNet.

    Used only in UPDATE for cross-frame / temporal candidate matching.
    Prefers ``scene_flow_offline_dir/{seq}/{curr}__{prev}.pt``; online SPFlowNet
    is a fallback when offline_only=false.
    """
    n0 = int(ori_coords.shape[0]) if ori_coords is not None else None
    flow = _load_scene_flow_offline(seq, curr, prev, n0_expected=n0)
    if flow is not None:
        return [flow.to(ori_coords.device)]
    if model_flow is not None:
        pred = predict_flow(model_flow, ori_coords, al_sur_sv_coords)
        _SCENE_FLOW_OFFLINE_STATS["online"] += 1
        if SCENE_FLOW_OFFLINE_SAVE_MISS and SCENE_FLOW_OFFLINE_DIR:
            try:
                out = pred[-1] if isinstance(pred, (list, tuple)) else pred
                _save_scene_flow_offline(seq, curr, prev, out)
            except Exception as e:
                print("[scene-flow-offline] save miss failed: {}".format(e), flush=True)
        return pred
    return None

_PIPELINE_PHASE = "IDLE"
_PIPELINE_STRICT = (
    os.environ.get("AGPO_PIPELINE_STRICT", "1").strip().lower()
    in ("1", "true", "yes", "on")
)

def _set_pipeline_phase(phase):
    """Announce and record the current role. One sentence: writing labels or training?"""
    global _PIPELINE_PHASE
    phase = str(phase).strip().upper()
    if phase not in ("IDLE", "UPDATE", "TRAIN", "VAL"):
        raise ValueError("unknown pipeline phase: {}".format(phase))
    _PIPELINE_PHASE = phase
    _role = {
        "IDLE": "idle",
        "UPDATE": "writing pseudo-labels (no grad)",
        "TRAIN": "training network on mid (with grad)",
        "VAL": "validation (no grad)",
    }[phase]
    print("[PIPELINE] phase={} — {}".format(phase, _role), flush=True)

def _assert_mid_write_allowed(where="mid"):
    """Hard boundary: only UPDATE may persist mid / seed_bank."""
    if not _PIPELINE_STRICT:
        return
    if _PIPELINE_PHASE != "UPDATE":
        raise RuntimeError(
            "refusing {} write in phase={} (only UPDATE may write labels)".format(
                where, _PIPELINE_PHASE
            )
        )

def _save_mid_npy(path, out_mid):
    """Persist mid rows; guarded so TRAIN cannot silently rewrite labels."""
    _assert_mid_write_allowed("mid")
    with open(path, "wb") as f:
        np.save(f, out_mid)

if HSAG_SEED_MODE not in ("hard", "soft"):
    raise ValueError("hsag_seed_mode must be hard or soft, got {}".format(HSAG_SEED_MODE))
if HSAG_UPDATE_MODE not in ("residual", "eq7", "fixed"):
    raise ValueError(
        "hsag_update_mode must be residual, eq7, or fixed, got {}".format(HSAG_UPDATE_MODE)
    )
os.environ["AGPO_HSAG_SEED_ANCHOR"] = str(HSAG_SEED_ANCHOR)
os.environ["AGPO_HSAG_SOURCE_THRESHOLD"] = str(HSAG_SOURCE_THRESHOLD)
os.environ["AGPO_HSAG_SOURCE_SMOOTH"] = str(HSAG_SOURCE_SMOOTH)
os.environ["AGPO_HSAG_POSITIVE_RESIDUAL"] = "1" if HSAG_POSITIVE_RESIDUAL else "0"
os.environ["AGPO_HSAG_BETA_RELAX"] = str(HSAG_BETA_RELAX)
os.environ["AGPO_HSAG_BETA_SCALE"] = str(HSAG_BETA_SCALE)
os.environ["AGPO_HSAG_SEED_MODE"] = HSAG_SEED_MODE
os.environ["AGPO_HSAG_UPDATE_MODE"] = HSAG_UPDATE_MODE
os.environ["AGPO_HSAG_CLG_FIRST"] = "1" if HSAG_CLG_FIRST else "0"
os.environ["AGPO_HSAG_PROTOTYPE_ENABLED"] = "1" if HSAG_PROTOTYPE_ENABLED else "0"
os.environ["AGPO_HSAG_PROTOTYPE_WEIGHT"] = str(HSAG_PROTOTYPE_WEIGHT)
os.environ["AGPO_HSAG_PROTOTYPE_TEMPERATURE"] = str(HSAG_PROTOTYPE_TEMPERATURE)
HSAG_TAU = float(config_yaml.get("hsag_tau", config_yaml.get("tau", 0.95)))
os.environ["AGPO_HSAG_TAU"] = str(HSAG_TAU)
print("[config] hsag_tau={}".format(HSAG_TAU), flush=True)

print(
    "[round63b] graph_mode={} freeze_gcn={}".format(
        GRAPH_MODE, GCN_FREEZE
    ),
    flush=True,
)

def _train_probability_rows(prob):
    """Decode an already probability-space matrix without another softmax."""
    if prob is None or prob.dim() != 2:
        return prob
    rows = prob.float().clamp_min(0.0)
    mass = rows.sum(dim=1, keepdim=True)
    normalized = rows / mass.clamp_min(1e-8)
    empty = (mass <= 1e-8).expand_as(normalized)
    if bool(empty.any()):
        uniform = torch.full_like(normalized, 1.0 / max(1, normalized.shape[1]))
        normalized = torch.where(empty, uniform, normalized)
    return normalized

SEED = int(config_yaml.get("seed", 42))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
CUDNN_DETERMINISTIC = bool(config_yaml.get("cudnn_deterministic", True))
CUDNN_BENCHMARK = bool(config_yaml.get("cudnn_benchmark", not CUDNN_DETERMINISTIC))
TORCH_NUM_THREADS = int(config_yaml.get("torch_num_threads", 0) or 0)
if TORCH_NUM_THREADS > 0:
    torch.set_num_threads(TORCH_NUM_THREADS)
torch.backends.cudnn.deterministic = CUDNN_DETERMINISTIC
torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
print(
    "[config] seed={} cudnn_deterministic={} cudnn_benchmark={} torch_num_threads={}".format(
        SEED, CUDNN_DETERMINISTIC, CUDNN_BENCHMARK, TORCH_NUM_THREADS
    )
)

os.environ["CUDA_VISIBLE_DEVICES"] =  config_yaml["CUDA_VISIBLE_DEVICES"]
use_cuda = torch.cuda.is_available()

data_base = config_yaml["data_base"]
sv_dir = config_yaml["sv_dir"]
log_pos = config_yaml["log_pos"]
os.makedirs(log_pos,exist_ok=True)

scale = [1 / 20, 1 / 20, 1 / 20]
batch_size = config_yaml["batch_size"]
sample_interval = config_yaml["sample_interval"]
window_size = config_yaml["sample_interval"]
update_rate = int(config_yaml.get("update_rate", 20))

max_points_update = int(config_yaml.get("max_points_update", 150000))

ENCODER_FEAT_LAYER = int(config_yaml.get("encoder_feat_layer", 2))
ENCODER_FEAT_LAYER = max(2, min(4, ENCODER_FEAT_LAYER))

UPDATE_SV_CAP = max(1000, int(config_yaml.get("update_sv_cap", 4000)))
UPDATE_SV_SAMPLE = max(UPDATE_SV_CAP, int(config_yaml.get("update_sv_sample", 10000)))

TRAIN_SV_CAP = max(1000, int(config_yaml.get("train_sv_cap", 3000)))
print(
    "[config] vram_knobs encoder_feat_layer={} update_sv_cap/sample={}/{} train_sv_cap={}".format(
        ENCODER_FEAT_LAYER, UPDATE_SV_CAP, UPDATE_SV_SAMPLE, TRAIN_SV_CAP
    )
)

PROTO_EMA = float(config_yaml.get("prototype_ema", 0.9))
PROTO_MIN_SAMPLES = int(config_yaml.get("prototype_min_samples", 4))
LAMBDA_PROTO = float(config_yaml.get("lambda_proto", 0.05))
AUX_LOSS_WARMUP_EPOCHS = int(config_yaml.get("aux_loss_warmup_epochs", 2))
AUX_LOSS_RAMP_EPOCHS = int(config_yaml.get("aux_loss_ramp_epochs", 4))
PSEUDO_UPDATE_START_EPOCH = int(config_yaml.get("pseudo_update_start_epoch", 2))
USE_ACTIVATED_AUX_LOSS = bool(config_yaml.get("use_activated_aux_loss", True))
PROTO_TEMP = float(config_yaml.get("proto_temperature", 0.07))
print(
    "[config] sample_interval={} update_rate={} (pseudo-label update every N epochs; 1 = every epoch)".format(
        sample_interval, update_rate
    )
)
config = data.config
kp = 7
pretrain = True
training_epochs = int(config_yaml.get("training_epochs", 60))
training_epochs_ls = 5

AGPO_SEED_SOURCE = str(config_yaml.get("agpo_seed_source", "clean_bank")).strip().lower()
STRICT_SUBMISSION_GATE = bool(config_yaml.get("strict_submission_gate", True))
MAX_TRAIN_STEPS = int(config_yaml.get("max_train_steps", 0) or 0)
MAX_VAL_STEPS = int(config_yaml.get("max_val_steps", 0) or 0)
VAL_INTERVAL = int(config_yaml.get("val_interval", 1) or 1)
SKIP_VAL = bool(config_yaml.get("skip_val", True))
INIT_CHECKPOINT = str(config_yaml.get("init_checkpoint", "") or "").strip()
RUN_NAME = str(config_yaml.get("run_name", "") or "").strip()
_START_EPOCH_RAW = config_yaml.get("start_epoch", 0)
START_EPOCH = int(_START_EPOCH_RAW or 0)
EVAL_ONLY = bool(config_yaml.get("eval_only", False))
SKIP_INITIAL_UPDATE = bool(config_yaml.get("skip_initial_update", False))
INIT_OPTIMIZER = str(config_yaml.get("init_optimizer", "") or "").strip()
PROTOTYPE_INIT_PATH = str(config_yaml.get("prototype_init_path", "") or "").strip()
LEARNING_RATE = float(config_yaml.get("learning_rate", 1e-3))
_split_override = config_yaml.get("split_override")
if _split_override:
    config["split"] = _split_override
    print("[config] split_override={}".format(_split_override))
if AGPO_SEED_SOURCE != "clean_bank":
    raise ValueError(
        "agpo_seed_source must be clean_bank: dense-GT seed construction "
        "was removed from this build. got {}".format(AGPO_SEED_SOURCE)
    )
print("[config] agpo_seed_source={} strict_gate={} training_epochs={} max_train_steps={} max_val_steps={} val_interval={}".format(
    AGPO_SEED_SOURCE, STRICT_SUBMISSION_GATE, training_epochs, MAX_TRAIN_STEPS, MAX_VAL_STEPS, VAL_INTERVAL))

mid_data_base = os.path.join(
    data_base,
    config_yaml["mid_data_base_format"].format(os.path.dirname(os.path.abspath(__file__)).split("/")[-1]),
)

_mid_folder_name = config_yaml["mid_data_base_format"].format(
    os.path.dirname(os.path.abspath(__file__)).split("/")[-1]
)
SEED_BANK_ENABLED = bool(config_yaml.get("seed_bank_enabled", True))

SEED_BANK_MIN_CONF = float(config_yaml.get("seed_bank_min_confidence", 0.92))
SEED_BANK_DYNAMIC_FLOOR = float(config_yaml.get("seed_bank_dynamic_floor", 0.0))
SEED_BANK_VOTES_NEW = int(config_yaml.get("seed_bank_votes_new", 2))
SEED_BANK_VOTES_RELABEL = int(config_yaml.get("seed_bank_votes_relabel", 3))
SEED_BANK_FREEZE_COMMITTED = bool(config_yaml.get("seed_bank_freeze_committed", False))
if STRICT_SUBMISSION_GATE:
    if SKIP_VAL:
        raise RuntimeError(
            "strict_submission_gate requires skip_val=false: "
            "best checkpoints must be selected by held-out validation mIoU, not pseudo-label self metrics"
        )
    if SEED_BANK_VOTES_NEW < 2:
        raise RuntimeError("strict_submission_gate requires seed_bank_votes_new >= 2")
    if SEED_BANK_VOTES_RELABEL < 2:
        raise RuntimeError("strict_submission_gate requires seed_bank_votes_relabel >= 2")

GRAPH_CONSENSUS_ONLY = bool(config_yaml.get("graph_consensus_only", False))

POST_UPDATE_CKPT_DIR = os.environ.get("AGPO_POST_UPDATE_CKPT_DIR", "").strip()
if not POST_UPDATE_CKPT_DIR and bool(config_yaml.get("post_update_ckpt_enabled", False)):
    POST_UPDATE_CKPT_DIR = str(
        config_yaml.get("post_update_ckpt_dir", "") or ""
    ).strip()
if POST_UPDATE_CKPT_DIR:
    print(
        "[config] post_update_ckpt_dir={} (snap mid+seed after UPDATE DONE)".format(
            POST_UPDATE_CKPT_DIR
        ),
        flush=True,
    )
print(
    "[config] pipeline_strict={} | schedule: UPDATE(full)→mid snapshot→TRAIN→VAL; "
    "fair CG/SG probe = SKIP UPDATE + fixed mid".format(
        int(_PIPELINE_STRICT)
    ),
    flush=True,
)

_seed_override = config_yaml.get("seed_bank_dir")
if _seed_override is not None and str(_seed_override).strip() != "":
    seed_bank_base = str(_seed_override).strip()
else:
    if _mid_folder_name.startswith("mid_"):
        seed_bank_base = os.path.join(data_base, "seed_bank_" + _mid_folder_name[4:])
    else:
        seed_bank_base = os.path.join(data_base, "seed_bank_" + _mid_folder_name)

if SEED_BANK_ENABLED:
    os.makedirs(seed_bank_base, exist_ok=True)
    print(
        "[config] seed_bank_base={} min_conf(relabel)={} dyn_floor(new)={} votes_new={} votes_relabel={}".format(
            seed_bank_base,
            SEED_BANK_MIN_CONF,
            SEED_BANK_DYNAMIC_FLOOR,
            SEED_BANK_VOTES_NEW,
            SEED_BANK_VOTES_RELABEL,
        )
    )
    print(
        "[config] seed bank writes .npy files only (GT under sequences/ is never modified); "
        "new or relabelled entries need confidence above the floor and repeated update votes; epoch-0 mid reset keeps the bank."
    )
else:
    print("[config] seed_bank_enabled=false (persistent seed bank disabled)")

def _copy_spp_seed_bank_to_agpo_workdir(src_root, dst_root, mode):
    if not src_root or not os.path.isdir(src_root):
        print("[seed_bank_copy] source dir not found, skipping:", src_root)
        return False
    mode = (mode or "if_empty").strip().lower()
    if mode not in ("if_empty", "always"):
        mode = "if_empty"
    os.makedirs(dst_root, exist_ok=True)
    if mode == "if_empty":
        for _root, _, files in os.walk(dst_root):
            if any(fn.endswith(".npy") for fn in files):
                print(
                    "[seed_bank_copy] work bank already has .npy files, skip copy from SPP (seed_bank_copy_mode=if_empty):",
                    dst_root,
                )
                return True
    else:
        removed = 0
        for root, _, files in os.walk(dst_root):
            for fn in files:
                if fn.endswith(".npy") or fn.endswith(".seed_state.pkl"):
                    try:
                        os.remove(os.path.join(root, fn))
                        removed += 1
                    except OSError:
                        pass
        print(
            "[seed_bank_copy] removed {} seed files from work bank (seed_bank_copy_mode=always)".format(
                removed
            )
        )
    ncp = 0
    for root, _, files in os.walk(src_root):
        for fn in files:
            if not fn.endswith(".npy"):
                continue
            src_path = os.path.join(root, fn)
            rel = os.path.relpath(src_path, src_root)
            dst_path = os.path.join(dst_root, rel)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copy2(src_path, dst_path)
            ncp += 1
    if ncp == 0:
        print("[seed_bank_copy] no .npy found in source dir:", src_root)
        return mode == "always"
    print("[seed_bank_copy] copied {} .npy files from SPP -> {}".format(ncp, dst_root))
    return True

_stage_dir_name = os.path.dirname(os.path.abspath(__file__)).split("/")[-1]
_spp1 = config_yaml.get("spp_phase1_seed_bank_dir")
if _spp1 is not None and str(_spp1).strip() != "":
    SPP_PHASE1_SEED_BANK = str(_spp1).strip()
else:

    _p1_mid_fmt = config_yaml.get("spp_phase1_mid_data_base_format", "mid_{}_GM")
    if _p1_mid_fmt is not None and str(_p1_mid_fmt).strip() != "":
        _p1_db = config_yaml.get("spp_phase1_data_base")
        if _p1_db is not None and str(_p1_db).strip() != "":
            _p1_root_for_mid = str(_p1_db).strip()
        else:
            _p1_root_for_mid = data_base
        SPP_PHASE1_SEED_BANK = os.path.join(
            _p1_root_for_mid, str(_p1_mid_fmt).strip().format(_stage_dir_name)
        )
        print(
            "[config] spp_phase1_seed_bank_dir not set, defaulting to the stage-1 mid copy: {}".format(
                SPP_PHASE1_SEED_BANK
            )
        )
    else:
        SPP_PHASE1_SEED_BANK = None

SEED_BANK_INIT_COPY = bool(config_yaml.get("seed_bank_init_copy_from_spp", True))
SEED_BANK_COPY_MODE = str(config_yaml.get("seed_bank_copy_mode", "if_empty")).strip()
_phase1_for_dataloader = SPP_PHASE1_SEED_BANK

if SEED_BANK_ENABLED and SPP_PHASE1_SEED_BANK and SEED_BANK_INIT_COPY:
    _workdir_ready = _copy_spp_seed_bank_to_agpo_workdir(
        SPP_PHASE1_SEED_BANK, seed_bank_base, SEED_BANK_COPY_MODE
    )
    if _workdir_ready:
        print(
            "[config] stage 2 uses the work seed bank only (merge writes {}); the SPP source is not stacked".format(
                seed_bank_base
            )
        )
        _phase1_for_dataloader = None
    else:
        print(
            "[config] nothing copied from SPP; the SPP dir is still read as an extra source (check path and copy mode)"
        )
elif SPP_PHASE1_SEED_BANK:
    print(
        "[config] spp_phase1_seed_bank_dir={} (with seed_bank_init_copy_from_spp=false the flow is SPP->mid->work bank)".format(
            SPP_PHASE1_SEED_BANK
        )
    )

_seed_kw = {
    "seed_bank_label": seed_bank_base if SEED_BANK_ENABLED else None,
    "seed_bank_phase1": _phase1_for_dataloader,
}

data_update = data_lseq.SmanticKITTI(
    data_base,
    2,
    window_size,
    scale,
    sv_dir=sv_dir,
    mid_label=mid_data_base,
    config=config,
    sample_interval=sample_interval,
    sample_dir="sv_sample_point_v3",
    kp = kp +1,
    **_seed_kw,
)

_UPDATE_SEQ_RR = bool(config_yaml.get("update_seq_roundrobin", False))
if _UPDATE_SEQ_RR:
    import collections as _collections
    _groups = _collections.OrderedDict()
    for _fp in list(data_update.files):
        _key = os.path.basename(os.path.dirname(str(_fp))) or "all"
        _groups.setdefault(_key, []).append(_fp)
    _inter = []
    _i = 0
    while True:
        _added = False
        for _k in _groups:
            if _i < len(_groups[_k]):
                _inter.append(_groups[_k][_i])
                _added = True
        if not _added:
            break
        _i += 1
    if _inter:
        data_update.files = _inter
        print("[config] update file order round-robin over {} groups {}".format(
            len(_groups), list(_groups.keys())))

_UPDATE_SHUFFLE_SEED = config_yaml.get("update_shuffle_seed", "")
if str(_UPDATE_SHUFFLE_SEED).strip() != "":
    _update_shuffle_seed = int(_UPDATE_SHUFFLE_SEED)
    _update_rng = random.Random(_update_shuffle_seed)
    _update_rng.shuffle(data_update.files)
    print("[config] update file order shuffled with seed {}".format(_update_shuffle_seed))

update_points_cap = max_points_update * max(1, int(data_update.batch_size))
print(
    "[config] max_points_update={} (voxel budget per path); data_update.batch_size={}; "
    "SkipHeavy triggers when locs.shape[0]>{} (=budget x batch, sparse_collate concatenates paths)".format(
        max_points_update, int(data_update.batch_size), update_points_cap
    )
)
data_train = data.SmanticKITTI(
    data_base,
    batch_size,
    1,
    scale,
    sv_dir=sv_dir,
    mid_label=mid_data_base,
    config=config,
    sample_interval=sample_interval,
    sample_dir="sv_sample_point_v3",
    kp=1,
    **_seed_kw,
)

data_val = data.SmanticKITTI(
    data_base,
    batch_size,
    1,
    scale,
    sv_dir=sv_dir,
    config=config,
    mid_label=mid_data_base,
    type="valid",
    sample_interval=1,
    sample_dir="sv_sample_point_v3",
    kp= 1,
    seed_bank_label=None,
    seed_bank_phase1=None,
)

evealer = np_ioueval.iouEval(data.N_CLASSES, 0)
evealer_up = np_ioueval.iouEval(data.N_CLASSES, 0)

evealer_svrefine = np_ioueval.iouEval(data.N_CLASSES, 0)
device = torch.device("cuda" if use_cuda else "cpu")

log_pos = os.path.join(
    log_pos, os.path.dirname(os.path.abspath(__file__)).split("/")[-1]
)
if not os.path.exists(log_pos):
    os.makedirs(log_pos, exist_ok=True)
log_path = os.path.join(log_pos, "snap")
if not os.path.exists(log_path):
    os.mkdir(log_path)
exp_name = "unet_{}_AGPO".format(data_train.scale[0])
if RUN_NAME:
    exp_name = "{}_{}".format(exp_name, RUN_NAME)
log_dir = os.path.join(log_path, exp_name)
if not os.path.exists(log_dir):
    os.mkdir(log_dir)
logs_dir = os.path.join(log_dir, "log.json")
if os.path.exists(logs_dir):
    logs = json.load(open(logs_dir, "r"))
else:
    logs = {}

unet = mdoel.Model(in_channels=1, out_channels=data.N_CLASSES)

_FLOW_CKPT = str(config_yaml.get('scene_flow_checkpoint', '')).strip()
if SCENE_FLOW_ENABLED:
    if SCENE_FLOW_OFFLINE_ONLY and SCENE_FLOW_OFFLINE_DIR:
        model = None
        print(
            '[config] scene_flow offline-only dir={} (SPFlowNet weights not loaded)'.format(
                SCENE_FLOW_OFFLINE_DIR
            )
        )
    else:
        if not _FLOW_CKPT:
            raise ValueError('scene_flow_checkpoint must be set when scene_flow_enabled=true')
        model = load_spflownet(_FLOW_CKPT, device='cuda')
        print('[checkpoint] GitHub SPFlowNet predictor restored from {}'.format(_FLOW_CKPT))
        if SCENE_FLOW_OFFLINE_DIR:
            print('[config] scene_flow offline dir={} only={} save_miss={}'.format(
                SCENE_FLOW_OFFLINE_DIR, SCENE_FLOW_OFFLINE_ONLY, SCENE_FLOW_OFFLINE_SAVE_MISS
            ))
else:
    model = None
    print('[config] scene_flow_enabled=false; SPFlowNet predictor is disabled')

DIFF_SV_GROUP = bool(config_yaml.get("sv_group_differentiable", False))
if DIFF_SV_GROUP:
    def _sv_group_differentiable(self, x, sv_info):

        idx = sv_info[1][0].to(x.device).long()
        cnt = sv_info[2][0].to(x.device).to(x.dtype).view(-1, 1)
        n = sv_info[0][0].shape[0]
        out = torch.zeros(n, x.shape[-1], device=x.device, dtype=x.dtype)
        out = out.index_add(0, idx, x)
        return out / cnt.clamp(min=1.0)
    PesudoLabelGenerator.sv_group = _sv_group_differentiable
    print("[config] sv_group is DIFFERENTIABLE -> SG/CG/Proto backprop into the segmentation net")
else:
    print("[config] sv_group keeps the original no_grad behaviour")

pl_generator = PesudoLabelGenerator(
    in_channels=unet.PLANES[-1], out_channels=data.N_CLASSES
)
pl_generator_f = PesudoLabelGenerator_f(
    in_channels=unet.PLANES[-1], out_channels=data.N_CLASSES
)
pl_generator = pl_generator.to(device)
pl_generator_f = pl_generator_f.to(device)
PL_STATE_INIT_PATH = str(config_yaml.get("pl_state_init_path", "") or "").strip()
if PL_STATE_INIT_PATH:
    _pl_state = torch.load(PL_STATE_INIT_PATH, map_location=device)
    _pl_missing = pl_generator.load_state_dict(_pl_state, strict=False)
    if _pl_missing.missing_keys or _pl_missing.unexpected_keys:
        print("[checkpoint] pl_generator missing={} unexpected={}".format(_pl_missing.missing_keys, _pl_missing.unexpected_keys), flush=True)
    print("[checkpoint] pl_generator restored from {}".format(PL_STATE_INIT_PATH))

unet = unet.to(device)

prototype_dir = os.path.join(log_dir, "prototypes")
os.makedirs(prototype_dir, exist_ok=True)
_proto_dim = int(unet.PLANES[-1])
_class_prototypes = torch.zeros(data.N_CLASSES, _proto_dim, device=device)
_prototype_valid = torch.zeros(data.N_CLASSES, dtype=torch.bool, device=device)
_proto_latest_path = os.path.join(prototype_dir, "prototypes_latest.pt")

def _load_prototypes_from_disk():
    global _class_prototypes, _prototype_valid
    source_path = PROTOTYPE_INIT_PATH or _proto_latest_path
    if os.path.isfile(source_path):
        ck = torch.load(source_path, map_location=device)
        _class_prototypes = ck["prototypes"].to(device).float()
        _prototype_valid = ck["valid"].to(device)
        print("Restore class prototypes from " + source_path)
    elif PROTOTYPE_INIT_PATH:
        print("[prototype] requested init path not found, keep fresh state: " + source_path)

def _load_prototypes_from_path(path):
    """Load prototypes from an explicit file (matching the init checkpoint)."""
    global _class_prototypes, _prototype_valid
    if not path:
        return False
    if not os.path.isfile(path):
        raise FileNotFoundError("prototype_init_path not found: {}".format(path))
    ck = torch.load(path, map_location=device)
    _class_prototypes = ck["prototypes"].to(device).float()
    _prototype_valid = ck["valid"].to(device)
    print("[checkpoint] prototypes restored from {} (valid={})".format(
        path, int(_prototype_valid.sum().item())))
    return True

def _save_prototypes_to_disk(epoch_idx):
    torch.save(
        {
            "prototypes": _class_prototypes.detach().cpu(),
            "valid": _prototype_valid.detach().cpu(),
            "epoch": int(epoch_idx),
        },
        _proto_latest_path,
    )
    torch.save(
        {
            "prototypes": _class_prototypes.detach().cpu(),
            "valid": _prototype_valid.detach().cpu(),
            "epoch": int(epoch_idx),
        },
        os.path.join(prototype_dir, "prototypes_epoch_{:04d}.pt".format(epoch_idx)),
    )

def _prototype_ema_update(feats_det, labels_det):
    global _class_prototypes, _prototype_valid
    if feats_det is None or labels_det is None or feats_det.numel() == 0:
        return
    labels_det = labels_det.view(-1).long()
    for c in range(1, data.N_CLASSES):
        m = labels_det == c
        if not m.any():
            continue
        n = int(m.sum().item())
        if n < PROTO_MIN_SAMPLES:
            continue
        batch_mu = feats_det[m].mean(dim=0)
        if _prototype_valid[c]:
            _class_prototypes[c] = (
                PROTO_EMA * batch_mu + (1.0 - PROTO_EMA) * _class_prototypes[c]
            )
        else:
            _class_prototypes[c] = batch_mu
            _prototype_valid[c] = True

def _prototype_contrastive_loss(feats, labels):
    if feats is None or labels is None or feats.numel() == 0:
        return feats.new_tensor(0.0) if feats is not None else torch.tensor(0.0, device=device)

    labels = labels.view(-1).long()
    act = (labels > 0) & _prototype_valid[labels]
    if not act.any():
        return feats.new_tensor(0.0)

    mu = torch.nn.functional.normalize(_class_prototypes.detach(), dim=1)
    xn = torch.nn.functional.normalize(feats, dim=1)
    logits = (xn @ mu.t()) / max(PROTO_TEMP, 1e-6)

    valid_col = _prototype_valid.unsqueeze(0).expand_as(logits)
    logits = logits.masked_fill(~valid_col, -1e4)
    return torch.nn.functional.cross_entropy(logits[act], labels[act])

class_weights = torch.ones(data.N_CLASSES).cuda()

class_weight_overrides = config_yaml.get("class_weight_overrides") or {}
if not isinstance(class_weight_overrides, dict):
    raise ValueError("class_weight_overrides must be a mapping")
for _k, _v in class_weight_overrides.items():
    _c = int(_k)
    _w = float(_v)
    if _c <= 0 or _c >= data.N_CLASSES:
        raise ValueError("invalid class weight override index: {}".format(_c))
    class_weights[_c] = _w
    print("[config] class_weight_override[{}]={}".format(_c, _w))
class_weights[0] = 0.0
criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=0)

trainable_params = list(filter(lambda p: p.requires_grad, unet.parameters())) + list(
    filter(lambda p: p.requires_grad, pl_generator.parameters())
)
optimizer = optim.Adam(trainable_params, lr=LEARNING_RATE)

print(
    "#classifer parameters",
    sum([x.nelement() for x in unet.parameters() if x.requires_grad]),
)
pretrain_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "pretrained",
    "pretrain-v1-42-ep200.pth",
)

def _load_snap_weights_agpo(unet, path):
    sd = torch.load(path)
    if not isinstance(sd, dict) or not sd:
        raise ValueError("empty or invalid checkpoint: {}".format(path))
    k0 = next(iter(sd.keys()))
    if k0.startswith("main_encoder.") or k0.startswith("decoder."):
        unet.load_state_dict(sd)
    else:
        unet.main_encoder.load_state_dict(sd)
        print(
            "[checkpoint] legacy checkpoint holds main_encoder only, the decoder stays randomly initialised; retrain a few epochs to save the full net"
        )

epoch_s = 0
snap = glob.glob(os.path.join(log_dir, "net*.pth"))

snap = [
    p for p in snap
    if os.path.basename(p).startswith("net-") and os.path.basename(p).endswith(".pth")
    and os.path.basename(p)[4:-4].isdigit()
]
snap = list(sorted(snap, key=lambda x: int(os.path.basename(x)[4:-4])))
train_first = True
if INIT_CHECKPOINT:
    if not os.path.isfile(INIT_CHECKPOINT):
        raise FileNotFoundError("init_checkpoint not found: {}".format(INIT_CHECKPOINT))
    _load_snap_weights_agpo(unet, INIT_CHECKPOINT)
    if INIT_OPTIMIZER:
        if not os.path.isfile(INIT_OPTIMIZER):
            raise FileNotFoundError("init_optimizer not found: {}".format(INIT_OPTIMIZER))
        try:
            optimizer.load_state_dict(torch.load(INIT_OPTIMIZER))
            for _pg in optimizer.param_groups:
                _pg["lr"] = LEARNING_RATE
            print("[checkpoint] optimizer restored from {}".format(INIT_OPTIMIZER))
        except ValueError as e:
            print("[checkpoint] optimizer incompatible after HSAG parameter-freeze; using fresh optimizer: {}".format(e))
    if bool(config_yaml.get("load_prototype_init", False)):
        _load_prototypes_from_path(PROTOTYPE_INIT_PATH)
    epoch_s = START_EPOCH
    train_first = True
    print(
        "[checkpoint] init_checkpoint={} ; epoch_s={} ; optimizer/prototypes are fresh".format(
            INIT_CHECKPOINT, epoch_s
        )
    )
elif snap:
    print("Restore from " + snap[-1])
    _load_snap_weights_agpo(unet, snap[-1])
    epoch_s = int(snap[-1].split("/")[-1].split(".")[0].split("-")[-1])

    optim_ckpt = snap[-1].replace("net-", "optim-")
    try:
        optimizer.load_state_dict(torch.load(optim_ckpt))
        for _pg in optimizer.param_groups:
            _pg["lr"] = LEARNING_RATE
        print("Restore optimizer from " + optim_ckpt)
    except Exception as e:
        print("Skip optimizer restore (use fresh optimizer):", e)
    train_first = False
    _load_prototypes_from_disk()
elif pretrain and os.path.isfile(pretrain_dir):
    print("Pertrained from {}".format(pretrain_dir))
    model_dict = unet.state_dict()
    pretrained_dict = {
        k: v for k, v in torch.load(pretrain_dir).items() if k in model_dict
    }
    model_dict.update(pretrained_dict)
    unet.load_state_dict(model_dict)

else:
    raise FileNotFoundError(
        "no init_checkpoint, no local snapshot, and pretrain file missing: {}".format(
            pretrain_dir
        )
    )

for i in range(20):
    os.makedirs(os.path.join(mid_data_base, "{:02d}".format(i)), exist_ok=True)

if SKIP_INITIAL_UPDATE and START_EPOCH == 0 and (not EVAL_ONLY):
    if os.path.isdir(mid_data_base):
        _n_mid = 0
        for _root, _dirs, _files in os.walk(mid_data_base):
            _n_mid += sum(1 for _f in _files if _f.endswith(".npy"))
        if _n_mid > 0:
            print(
                "[mid] skip_initial_update=true: clearing stale mid ({} npy) at {}".format(
                    _n_mid, mid_data_base
                )
            )
            shutil.rmtree(mid_data_base)
            for i in range(20):
                os.makedirs(os.path.join(mid_data_base, "{:02d}".format(i)), exist_ok=True)
sys.stdout.flush()
skip_val = SKIP_VAL

FAST_MODE = bool(config_yaml.get("fast_mode", False))

MAX_UPDATE_STEPS = int(config_yaml.get("max_update_steps", 300))

EPOCH_SF_START = 10

CLASS_THRESHOLD_BASE = 0.8
CLASS_THRESHOLD_FALLBACK = 0.6

MINORITY_CLASS_THRESHOLD_BASE = 0.55
MINORITY_CLASS_THRESHOLD_FALLBACK = 0.35

MINORITY_CLASS_INDICES = [2, 3, 4, 5, 6, 7, 8, 12]

TEMPORAL_CACHE_PATH = str(config_yaml.get("temporal_cache_path", "") or "").strip()
TEMPORAL_GATE_ENABLED = bool(config_yaml.get("temporal_gate_enabled", False)) and bool(
    TEMPORAL_CACHE_PATH
)
TEMPORAL_FRAME_LRU = max(8, int(config_yaml.get("temporal_frame_lru", 64)))
_TEMPORAL_CACHE = None
_TEMPORAL_CRB_LB = None
_TEMPORAL_CRB_CLASS = None

_TEMPORAL_STATS = {
    "lookups": 0,
    "miss_frame": 0,
    "hard": 0,
    "soft": 0,
    "neg": 0,
    "ignore": 0,
    "hard_gt_n": 0,
    "hard_gt_correct": 0,
    "soft_gt_n": 0,
    "soft_gt_correct": 0,
    "type1": 0,
    "type2": 0,
    "format": "",
}

def _temporal_is_slim_dir(path):
    p = path
    return bool(p) and os.path.isdir(p) and os.path.isfile(os.path.join(p, "meta.pkl"))

def _load_temporal_cache():
    """Load cache index/meta. Slim dir = lazy per-frame; pickle = legacy eager."""
    global _TEMPORAL_CACHE, _TEMPORAL_CRB_LB, _TEMPORAL_CRB_CLASS
    if _TEMPORAL_CACHE is not None:
        return _TEMPORAL_CACHE
    if not TEMPORAL_CACHE_PATH:
        _TEMPORAL_CACHE = {"format": "empty", "frames": {}}
        _TEMPORAL_CRB_LB = np.zeros((20, 5), dtype=np.float32)
        _TEMPORAL_CRB_CLASS = np.zeros((20,), dtype=np.float32)
        return _TEMPORAL_CACHE
    if _temporal_is_slim_dir(TEMPORAL_CACHE_PATH):
        import pickle

        with open(os.path.join(TEMPORAL_CACHE_PATH, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        crb_path = os.path.join(TEMPORAL_CACHE_PATH, "crb.npz")
        if os.path.isfile(crb_path):
            crb = np.load(crb_path)
            _TEMPORAL_CRB_LB = np.asarray(crb["lb"], dtype=np.float32)
            _TEMPORAL_CRB_CLASS = np.asarray(crb["class_lb"], dtype=np.float32)
        else:
            _TEMPORAL_CRB_LB = np.zeros((20, 5), dtype=np.float32)
            _TEMPORAL_CRB_CLASS = np.zeros((20,), dtype=np.float32)
        _TEMPORAL_CACHE = {
            "format": "slim_npz_v1",
            "root": TEMPORAL_CACHE_PATH,
            "meta": meta,
            "frames": {},
        }
        _TEMPORAL_STATS["format"] = "slim_npz_v1"
        print(
            "[config] temporal_cache slim_dir={} lru={} crb={}x{} gate={}".format(
                TEMPORAL_CACHE_PATH,
                TEMPORAL_FRAME_LRU,
                int(_TEMPORAL_CRB_LB.shape[0]),
                int(_TEMPORAL_CRB_LB.shape[1]),
                TEMPORAL_GATE_ENABLED,
            )
        )
        return _TEMPORAL_CACHE

    import pickle

    with open(TEMPORAL_CACHE_PATH, "rb") as f:
        raw = pickle.load(f)
    frames_slim = {}
    for key, fr in (raw.get("frames") or {}).items():
        n_sv = int(fr["n_sv"])
        vote_n = np.asarray(
            fr.get("seed_vote_n", np.zeros((n_sv,), dtype=np.int16)), dtype=np.int16
        )
        hist = np.zeros((n_sv, 20), dtype=np.uint8)
        votes = fr.get("seed_vote_labs")
        if votes is not None:
            for sid, labs in enumerate(votes):
                for lab in labs or []:
                    lab = int(lab)
                    if 0 < lab < 20 and hist[sid, lab] < 255:
                        hist[sid, lab] += 1
                s = int(hist[sid].sum())
                if s > 0:
                    vote_n[sid] = s
        frames_slim[key] = {
            "n_sv": n_sv,
            "range_bin": np.asarray(fr["range_bin"], dtype=np.int16),
            "vote_n": vote_n,
            "vote_hist": hist,
            "gt_lab": np.asarray(
                fr.get("gt_lab", np.zeros((n_sv,), dtype=np.int16)), dtype=np.int16
            ),
        }
    n_rbin = 5
    lb = np.zeros((20, n_rbin), dtype=np.float32)
    for key, v in (raw.get("crb") or {}).items():
        cls, rb = int(key[0]), int(key[1])
        if 0 <= cls < 20 and 0 <= rb < n_rbin:
            lb[cls, rb] = float(v.get("lb", 0.0))
    class_lb = np.zeros((20,), dtype=np.float32)
    for cls, v in (raw.get("crb_class") or {}).items():
        c = int(cls)
        if 0 <= c < 20:
            class_lb[c] = float(v.get("lb", 0.0))
    _TEMPORAL_CRB_LB = lb
    _TEMPORAL_CRB_CLASS = class_lb
    _TEMPORAL_CACHE = {
        "format": "pickle_slimmed",
        "frames": frames_slim,
        "meta": raw.get("meta", {}),
    }
    _TEMPORAL_STATS["format"] = "pickle_slimmed"
    print(
        "[config] temporal_cache loaded(slimmed) path={} frames={} gate={}".format(
            TEMPORAL_CACHE_PATH,
            len(frames_slim),
            TEMPORAL_GATE_ENABLED,
        )
    )
    return _TEMPORAL_CACHE

if TEMPORAL_GATE_ENABLED:
    _load_temporal_cache()

LAMBDA_SG = float(config_yaml.get("lambda_sg", 0.1))
LAMBDA_CG = float(config_yaml.get("lambda_cg", 0.2))

def _aux_loss_scale(epoch):
    """Return the self-training multiplier for the current epoch."""
    if AUX_LOSS_WARMUP_EPOCHS > 0 and epoch < AUX_LOSS_WARMUP_EPOCHS:
        return 0.0
    if AUX_LOSS_RAMP_EPOCHS <= 0:
        return 1.0
    ramp_step = float(epoch - AUX_LOSS_WARMUP_EPOCHS + 1)
    return min(1.0, ramp_step / float(AUX_LOSS_RAMP_EPOCHS))

def _empty_cache():

    return

def _clear_cuda_for_inference(models=None):
    """
    Best-effort CUDA cleanup before large inference/update stage.
    This does NOT remove optimizer states, but it helps reduce grads/buffers/fragmentation.
    """
    if models is not None:
        for m in models:
            if m is None:
                continue
            try:
                m.zero_grad(set_to_none=True)
            except TypeError:

                m.zero_grad()

            for p in m.parameters():
                p.grad = None
    _empty_cache()
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass

def _get_class_balanced_trust_mask(sv_prob_curr, pseudo_label_orig, num_classes,
                                     minority_class_indices, device):
    max_Q_orig = sv_prob_curr.max(dim=1)[0]
    trust_mask = torch.zeros(sv_prob_curr.shape[0], dtype=torch.bool, device=device)

    for c_idx in range(num_classes):
        if c_idx == 0:
            continue
        class_mask = (pseudo_label_orig == c_idx)
        if c_idx in minority_class_indices:

            threshold = MINORITY_CLASS_THRESHOLD_BASE
            fallback_threshold = MINORITY_CLASS_THRESHOLD_FALLBACK
        else:

            threshold = CLASS_THRESHOLD_BASE
            fallback_threshold = CLASS_THRESHOLD_FALLBACK

        class_trust = class_mask & (max_Q_orig >= threshold)
        if class_trust.sum() == 0:

            class_trust = class_mask & (max_Q_orig >= fallback_threshold)
        trust_mask = trust_mask | class_trust

    if trust_mask.sum() == 0:
        trust_mask = max_Q_orig >= 0.4

    return trust_mask

def _build_agpo_sv_gt_clean_bank(mid_gt_sv, sv_info):
    n_sv = int(sv_info[0][0].shape[0])
    out = torch.zeros(
        (n_sv, data.N_CLASSES), dtype=torch.float32, device=mid_gt_sv.device
    )
    lab = mid_gt_sv.long()
    valid = (lab > 0) & (lab < data.N_CLASSES)
    if valid.any():
        out[valid] = torch.nn.functional.one_hot(
            lab[valid], num_classes=data.N_CLASSES
        ).float()
    return out, valid

def _seed_bank_state_path(bank_npy_path):
    base, _ = os.path.splitext(bank_npy_path)
    return base + ".seed_state.pkl"

def _source_aware_beta_from_R(R_c, tau):
    """Source-aware beta shared with the active pseudo-label generator.

    The old (R_c / max R_c) * tau formula is inverted for rare classes:
    a class with almost no source gets a near-zero threshold.  The generator
    already uses a support-saturating relaxation, so the train-side candidate
    gate must use exactly the same function.
    """
    relax = float(os.environ.get("AGPO_HSAG_BETA_RELAX", "0.40"))
    scale = float(os.environ.get("AGPO_HSAG_BETA_SCALE", "32.0"))
    supported = tau * (
        1.0
        - relax * (R_c / torch.clamp(R_c + scale, min=1e-8))
    )
    return torch.where(R_c > 0, supported, torch.ones_like(R_c))

def _compute_beta_c_q_orig(sv_prob_logits, num_classes, tau):
    Q_orig = torch.softmax(sv_prob_logits, dim=1)
    max_Q_orig, pseudo_label_orig = Q_orig.max(dim=1)
    R_c = []
    for c in range(num_classes):
        mask_c = (pseudo_label_orig == c) & (max_Q_orig > tau)
        R_c.append(mask_c.sum().float())
    R_c = torch.stack(R_c, dim=0)
    return _source_aware_beta_from_R(R_c, tau)

def _seed_bank_qu_and_beta_per_sv(sv_prob_logits, sv_prob_updated, num_classes, tau):
    device = sv_prob_logits.device
    beta_c = _compute_beta_c_q_orig(sv_prob_logits, num_classes, tau)
    Qu = _train_probability_rows(sv_prob_updated)
    if Qu.dim() != 2:
        N = 0
        return Qu, None, None, None, beta_c
    N, C = Qu.shape
    lab_all = Qu.max(dim=1)[1]
    pred_conf_all = Qu[torch.arange(N, device=device), lab_all]
    beta_i = beta_c[lab_all.clamp(min=0, max=C - 1)]
    return Qu, lab_all, pred_conf_all, beta_i, beta_c

def _fmt_acc_ratio(num, den):
    if den == 0:
        return "n/a"
    return "{0:1.5f}".format(num / den)

def _benchmark_update_steps_estimate(data_update):
    bs = max(int(getattr(data_update, "batch_size", 1)), 1)
    si = int(getattr(data_update, "sample_interval", 1))
    return len(data_update.files) * (si // 2) // bs

def _count_update_inner_steps(data_update):
    n = 0
    for batch_loader in data_update.get_data_loader():
        n += len(batch_loader)
    return n

def _dedupe_seed_rows(cr, cc, cb, cf=None):
    if cr is None or len(cr) == 0:
        return cr, cc, cb, cf
    cf_arr = None if cf is None else np.asarray(cf, dtype=np.float64).reshape(-1)
    best = {}
    for i in range(cr.shape[0]):
        sid = int(cr[i, 0])
        lab = int(cr[i, 1])
        conf = float(cc[i])
        beta = float(cb[i])
        floor = float(cf_arr[i]) if cf_arr is not None and i < len(cf_arr) else 0.0
        if (sid not in best or conf > best[sid][1] or (conf == best[sid][1] and floor < best[sid][3])):
            best[sid] = (lab, conf, beta, floor)
    ids = sorted(best.keys())
    cr2 = np.array([[s, best[s][0]] for s in ids], dtype=np.int64)
    cc2 = np.array([best[s][1] for s in ids], dtype=np.float64)
    cb2 = np.array([best[s][2] for s in ids], dtype=np.float64)
    cf2 = (
        np.array([best[s][3] for s in ids], dtype=np.float64)
        if cf_arr is not None else None
    )
    return cr2, cc2, cb2, cf2

def _strict_submission_floor_for_class(label):
    """Per-class submission floor (global dynamic floor).

    Legacy path keeps global dynamic floor with optional class raises.
    """
    floor = float(SEED_BANK_DYNAMIC_FLOOR)
    c = int(label)
    return floor

def _merge_seed_bank_file(
    bank_npy_path,
    candidate_rows,
    candidate_conf,
    candidate_beta_thr,
    protected_sv,
    votes_new,
    votes_relabel,
    min_conf,
    dynamic_floor,
    extra_rows=None,
    extra_conf=None,
    extra_beta=None,
    candidate_floor=None,
    extra_floor=None,
    epoch=None,
):
    if not SEED_BANK_ENABLED or bank_npy_path is None:
        return
    _assert_mid_write_allowed("seed_bank")

    if protected_sv is None:
        protected = set()
    elif isinstance(protected_sv, torch.Tensor):
        protected = set(
            int(x) for x in protected_sv.detach().cpu().reshape(-1).tolist()
        )
    elif isinstance(protected_sv, np.ndarray):
        protected = set(int(x) for x in np.asarray(protected_sv).reshape(-1).tolist())
    else:
        protected = set(int(x) for x in protected_sv)
    state_path = _seed_bank_state_path(bank_npy_path)
    if os.path.isfile(state_path):
        with open(state_path, "rb") as sf:
            state = pickle.load(sf)
    else:
        state = {"new": {}, "rel": {}}
    if not isinstance(state, dict):
        state = {"new": {}, "rel": {}}
    state.setdefault("new", {})
    state.setdefault("rel", {})
    committed = {}
    if os.path.isfile(bank_npy_path):
        old = np.load(open(bank_npy_path, "rb"))
        old = np.asarray(old, dtype=np.int64)
        if old.size and old.ndim == 2 and old.shape[1] >= 2:
            for row in old:
                committed[int(row[0])] = int(row[1])

    cr = np.asarray(candidate_rows, dtype=np.int64)
    if cr.size == 0:
        cr = np.zeros((0, 2), dtype=np.int64)
    elif cr.ndim != 2 or cr.shape[1] < 2:
        cr = np.zeros((0, 2), dtype=np.int64)
    cc = np.asarray(candidate_conf, dtype=np.float64).reshape(-1)
    if len(cc) != cr.shape[0]:
        cc = np.zeros((cr.shape[0],), dtype=np.float64)
    cb = (
        np.asarray(candidate_beta_thr, dtype=np.float64).reshape(-1)
        if candidate_beta_thr is not None
        else np.zeros((cr.shape[0],), dtype=np.float64)
    )
    if len(cb) != cr.shape[0]:
        cb = np.zeros((cr.shape[0],), dtype=np.float64)
    if candidate_floor is None:
        cf = np.full((cr.shape[0],), float(dynamic_floor), dtype=np.float64)
    else:
        cf = np.asarray(candidate_floor, dtype=np.float64).reshape(-1)
        if len(cf) != cr.shape[0]:
            cf = np.full((cr.shape[0],), float(dynamic_floor), dtype=np.float64)
    if extra_rows is not None and len(extra_rows) > 0:
        er = np.asarray(extra_rows, dtype=np.int64)
        ec = (
            np.asarray(extra_conf, dtype=np.float64).reshape(-1)
            if extra_conf is not None
            else np.zeros((er.shape[0],), dtype=np.float64)
        )
        eb = (
            np.asarray(extra_beta, dtype=np.float64).reshape(-1)
            if extra_beta is not None
            else np.zeros((er.shape[0],), dtype=np.float64)
        )
        if len(ec) != er.shape[0]:
            ec = np.zeros((er.shape[0],), dtype=np.float64)
        if len(eb) != er.shape[0]:
            eb = np.zeros((er.shape[0],), dtype=np.float64)
        if extra_floor is None:
            ef = np.full((er.shape[0],), float(dynamic_floor), dtype=np.float64)
        else:
            ef = np.asarray(extra_floor, dtype=np.float64).reshape(-1)
            if len(ef) != er.shape[0]:
                ef = np.full((er.shape[0],), float(dynamic_floor), dtype=np.float64)
        keep = [
            j
            for j in range(er.shape[0])
            if int(er[j, 0]) not in committed and int(er[j, 0]) not in protected
        ]
        if keep:
            keep = np.array(keep, dtype=np.int64)
            er, ec, eb, ef = er[keep], ec[keep], eb[keep], ef[keep]
            if cr.size == 0:
                cr, cc, cb, cf = er, ec, eb, ef
            else:
                cr = np.vstack([cr, er])
                cc = np.concatenate([cc, ec])
                cb = np.concatenate([cb, eb])
                cf = np.concatenate([cf, ef])
    cr, cc, cb, cf = _dedupe_seed_rows(cr, cc, cb, cf)
    if cf is None or len(cf) != cr.shape[0]:
        cf = np.full((cr.shape[0],), float(dynamic_floor), dtype=np.float64)
    if STRICT_SUBMISSION_GATE and cr.shape[0] > 0:
        cf = np.asarray(cf, dtype=np.float64).reshape(-1).copy()
        for _i in range(cr.shape[0]):
            cf[_i] = max(
                float(cf[_i]),
                _strict_submission_floor_for_class(int(cr[_i, 1])),
            )

    if cr.size == 0 or cr.ndim != 2 or cr.shape[1] < 2:
        with open(state_path, "wb") as sf:
            pickle.dump(state, sf)
        return
    for i in range(cr.shape[0]):
        sid = int(cr[i, 0])
        lab = int(cr[i, 1])
        row_conf = float(cc[i]) if i < len(cc) else 0.0
        beta_dyn = float(cb[i]) if i < len(cb) else 0.0
        if sid in protected:
            continue
        if sid in committed and SEED_BANK_FREEZE_COMMITTED:
            continue

        if sid not in committed:
            floor_i = float(cf[i]) if i < len(cf) else float(dynamic_floor)
            thr = max(beta_dyn, floor_i)
            if row_conf < thr:
                continue
        else:
            floor_i = float(cf[i]) if i < len(cf) else float(dynamic_floor)
            thr = max(beta_dyn, min_conf, floor_i)
            if row_conf < thr:
                continue
        if sid not in committed:
            _now_epoch = int(epoch) if epoch is not None else -1
            _entry = state["new"].get(sid)
            if _entry is None or int(_entry[0]) != lab:
                state["new"][sid] = [lab, 1, _now_epoch, _now_epoch]
            else:
                _last_epoch = int(_entry[2]) if len(_entry) > 2 else -1
                _first_epoch = int(_entry[3]) if len(_entry) > 3 else _last_epoch
                if _now_epoch < 0 or _last_epoch != _now_epoch:
                    _entry[1] = int(_entry[1]) + 1
                    _entry[2] = _now_epoch
                _entry[3] = _first_epoch
                state["new"][sid] = _entry
            if int(state["new"][sid][1]) >= max(1, int(votes_new)):
                committed[sid] = lab
                del state["new"][sid]
                state["rel"].pop(sid, None)
        else:
            if committed[sid] == lab:
                state["new"].pop(sid, None)
                state["rel"].pop(sid, None)
                continue
            if sid not in state["rel"] or state["rel"][sid][0] != lab:
                state["rel"][sid] = [lab, 1]
            else:
                state["rel"][sid][1] += 1
            if state["rel"][sid][1] >= votes_relabel:
                committed[sid] = lab
                del state["rel"][sid]
                state["new"].pop(sid, None)

    if not committed:
        if os.path.isfile(bank_npy_path):
            os.remove(bank_npy_path)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        with open(state_path, "wb") as sf:
            pickle.dump(state, sf)
        return
    ids = sorted(committed.keys())
    out = np.array([[i, committed[i]] for i in ids], dtype=np.int64)
    os.makedirs(os.path.dirname(bank_npy_path), exist_ok=True)
    with open(bank_npy_path, "wb") as f:
        np.save(f, out)
    with open(state_path, "wb") as sf:
        pickle.dump(state, sf)

for epoch in range(epoch_s, training_epochs):

    stats = {}
    start = time.time()
    train_loss = 0
    batch_loss = []
    mid = time.time()

    if str(epoch) not in logs.keys():
        logs[str(epoch)] = {"epoch": epoch, "TrainLoss": 0, "mIoU": 0, "ValData": ""}
    show_time = 5

    _do_pseudo_update = False
    if train_first and not EVAL_ONLY:
        if epoch == 0 and (not SKIP_INITIAL_UPDATE):
            _do_pseudo_update = True
        elif epoch > 0 and (epoch % update_rate == 0) and (epoch >= PSEUDO_UPDATE_START_EPOCH):
            _do_pseudo_update = True
    if _do_pseudo_update:
        torch.multiprocessing.set_sharing_strategy('file_system')
        evealer_up.reset()
        _set_pipeline_phase("UPDATE")

        unet.eval()
        pl_generator.eval()
        pl_generator_f.eval()
        _clear_cuda_for_inference(models=[unet, pl_generator, pl_generator_f])
        print(
            "[UPDATE] role=label_factory | grad=OFF (inference_mode) | "
            "HSAG refine Q only | no SG/CG loss | writes mid/seed | "
            "temporal uses offline scene_flow when configured",
            flush=True,
        )

        update_heartbeat_every_s = 60
        update_no_progress_warn_s = 300
        _update_last_progress_t = time.time()
        _update_last_heartbeat_t = time.time()
        if not epoch:
            if os.path.exists(mid_data_base):
                shutil.rmtree(mid_data_base)

            for i in range(20):
                os.makedirs(os.path.join(mid_data_base, "{:02d}".format(i)), exist_ok=True)
        start = time.time()
        counts_t = 0
        counts_a = 0

        counts_seed_t = 0
        counts_seed_a = 0
        counts_prop_t = 0
        counts_prop_a = 0

        counts_gt_t = 0
        counts_gt_a = 0
        counts_seed_gt_t = 0
        counts_seed_gt_a = 0
        counts_prop_gt_t = 0
        counts_prop_gt_a = 0
        counts_gt_by_class_t = np.zeros((data.N_CLASSES,), dtype=np.int64)
        counts_gt_by_class_a = np.zeros((data.N_CLASSES,), dtype=np.int64)

        with torch.inference_mode():
            total_steps_exact = _count_update_inner_steps(data_update)
            _benchmark_est = _benchmark_update_steps_estimate(data_update)
            _si = int(getattr(data_update, "sample_interval", 0))
            _bs = int(getattr(data_update, "batch_size", 0))
            _nf = len(data_update.files)

            print(
                f"[UPDATE] tqdm total={total_steps_exact} (exact pbar) | benchmark estimate={_benchmark_est} "
                f"= len(files)*(sample_interval//2)//batch_size = {_nf}*{_si // 2}//{_bs}"
            )
            if FAST_MODE:
                total_steps = min(total_steps_exact, MAX_UPDATE_STEPS)
            else:
                total_steps = total_steps_exact

            with tqdm.tqdm(total=total_steps) as pbar:
                time_s = time.time()

                update_steps = 0
                skip_heavy_frames = 0

                _warned_tacc_na = [False]

                def _maybe_warn_tacc_na():
                    if (
                        not _warned_tacc_na[0]
                        and update_steps >= 80
                        and counts_t == 0
                        and skip_heavy_frames >= 60
                    ):
                        _warned_tacc_na[0] = True
                        print(
                            "[UPDATE] Tacc has been n/a for a while: counts_t=0. "
                            "If SkipHeavy grows with the step count, frames are skipped because their point count > max_points_update (currently {}), "
                            "so raise max_points_update in the yaml (per-path budget x batch_size); "
                            "otherwise trust_svm is empty (e.g. no mid labels for the first frame).".format(
                                update_points_cap
                            )
                        )

                for i, batch_loader in enumerate(data_update.get_data_loader()):

                    now_t = time.time()
                    if now_t - _update_last_heartbeat_t >= update_heartbeat_every_s:
                        dt = now_t - _update_last_progress_t
                        print(
                            f"[UPDATE HEARTBEAT] epoch={epoch} outer_i={i} update_steps={update_steps} "
                            f"no_progress_for={dt:.1f}s total_steps={total_steps} counts_t={counts_t} counts_a={counts_a}"
                        )
                        _update_last_heartbeat_t = now_t

                    sur_sv_feature_list = [None for tmp in range(data_update.batch_size)]
                    sur_sv_feature_coords_list = [None for tmp in data_update.current_data]
                    sur_sv_gt_list = [None for tmp in data_update.current_data]
                    sur_sv_frame_key_list = [None for tmp in range(data_update.batch_size)]
                    lgs = [None for tmp in data_update.current_data]
                    sur_sv_lg_feat_list = [None for tmp in data_update.current_data]
                    ini_mean_features = [None for tmp in data_update.current_data]
                    ini_ori_coords = [None for tmp in data_update.current_data]
                    ini_mid_gt_sv = [None for tmp in data_update.current_data]
                    sm_mean_features = [None for tmp in data_update.current_data]
                    sm_ori_coords = [None for tmp in data_update.current_data]
                    sm_mid_gt_sv = [None for tmp in data_update.current_data]
                    sur_sv_prob_list = [None for tmp in range(data_update.batch_size)]
                    sm_sv_prob = [None for tmp in data_update.current_data]

                    sur_sv_encoder_feat_list = [None for tmp in range(data_update.batch_size)]
                    ini_encoder_feat_list = [None for tmp in data_update.current_data]
                    sm_encoder_feat_list = [None for tmp in data_update.current_data]
                    poses = []
                    for idx, batch in enumerate(batch_loader):

                        _empty_cache()
                        is_seed_frame = (idx == 0)
                        locs = batch["x"][0][0]
                        feats = batch["x"][1][0]

                        if locs.shape[0] > update_points_cap:

                            skip_heavy_frames += 1
                            pbar.set_postfix(
                                {
                                    "Tacc": _fmt_acc_ratio(counts_a, counts_t),
                                    "SkipHeavy": int(skip_heavy_frames),
                                }
                            )
                            pbar.update(1)
                            update_steps += 1
                            _update_last_progress_t = time.time()
                            _maybe_warn_tacc_na()
                            if FAST_MODE and update_steps >= MAX_UPDATE_STEPS:
                                break
                            continue

                        x = ME.SparseTensor(feats.float(), coordinates=locs, device=device)

                        y = batch["y"][0].to(device)
                        if not idx:
                            poses = [
                                torch.cat(batch["poses"], dim=0).float(),
                                torch.cat(batch["poses"], dim=0).float(),
                            ]
                        else:

                            if len(poses) == 0:
                                poses = [
                                    torch.cat(batch["poses"], dim=0).float(),
                                    torch.cat(batch["poses"], dim=0).float(),
                                ]
                            else:
                                poses.pop(0)
                                poses.append(torch.cat(batch["poses"], dim=0).float())

                        predictions, mid_features, res_m = unet(x,)
                        n_p = [
                            predictions.F[predictions.C[:, 0] == pidx][
                                batch["reverse_index"][pidx][0]
                            ]
                            for pidx in range(predictions.C[:, 0].max() + 1)
                        ]

                        mid_f = [
                            mid_features.F[predictions.C[:, 0] == pidx][
                                batch["reverse_index"][pidx][0]
                            ]
                            for pidx in range(mid_features.C[:, 0].max() + 1)
                        ]

                        encoder_layer_idx = ENCODER_FEAT_LAYER
                        encoder_feat_sparse = res_m[encoder_layer_idx]

                        encoder_feat_list = []
                        stride_map = {2: 4, 3: 8, 4: 16}
                        stride = stride_map.get(encoder_layer_idx, 8)
                        feat_dim_map = {2: 64, 3: 128, 4: 256}
                        default_feat_dim = feat_dim_map.get(encoder_layer_idx, 128)

                        num_batches = predictions.C[:, 0].max() + 1
                        for pidx in range(num_batches):

                            batch_mask = encoder_feat_sparse.C[:, 0] == pidx
                            if batch_mask.sum() > 0:

                                batch_encoder_feat = encoder_feat_sparse.F[batch_mask]
                                encoder_coords = encoder_feat_sparse.C[batch_mask][:, 1:]
                                original_coords = batch["o_coords"][pidx][0]

                                scaled_encoder_coords_np = (encoder_coords.cpu().numpy() * stride).astype(np.float32)
                                original_coords_np = original_coords.cpu().numpy().astype(np.float32)

                                tree = cKDTree(original_coords_np)
                                _, nearest_indices = tree.query(scaled_encoder_coords_np, k=1)

                                encoder_feat_mapped = torch.zeros(
                                    original_coords.shape[0],
                                    batch_encoder_feat.shape[1],
                                    device=batch_encoder_feat.device
                                )
                                encoder_feat_mapped[nearest_indices] = batch_encoder_feat

                                encoder_feat_list.append(encoder_feat_mapped)
                            else:

                                encoder_feat_list.append(
                                    torch.zeros(
                                        batch["o_coords"][pidx][0].shape[0],
                                        encoder_feat_sparse.F.shape[1] if encoder_feat_sparse.F.numel() > 0 else default_feat_dim,
                                        device=predictions.F.device
                                    )
                                )

                        start_idx = 0

                        for pidx in range(predictions.C[:, 0].max() + 1):
                            optimizer.zero_grad()

                            _empty_cache()

                            fid = batch["idx"][pidx]
                            seq_id = batch["seq_idx"][pidx]

                            _seq_paths = data_update.current_data[seq_id][1]
                            _slen = len(_seq_paths)
                            if _slen == 0:
                                continue
                            fid_safe = min(int(fid), _slen - 1)
                            infile = _seq_paths[fid_safe]
                            _infile_norm = str(infile).replace("\\", "/")
                            seq_idx = _infile_norm.split("/")[-3]
                            f_idx = _infile_norm.split("/")[-1].split(".")[0]

                            single_pre = n_p[pidx]

                            mid_feature = mid_f[pidx]

                            mid_gt = y[
                                start_idx : start_idx
                                + batch["reverse_index"][pidx][0].shape[0]
                            ]
                            mid_coord = batch
                            sv_info = batch["svs"][pidx]
                            mid_sv = batch["mid_sv"][pidx]

                            sv_info[0] = [sv_info[0].flatten()]
                            sv_info[1] = [sv_info[1].flatten()]
                            sv_info[2] = [sv_info[2].flatten()]
                            sv_info[3] = torch.unique(torch.cat(sv_info[3]).long()).long()

                            sv_prob = pl_generator.sv_group(single_pre, sv_info)

                            mean_features = pl_generator.sv_group(mid_feature, sv_info)

                            encoder_feat_dense = encoder_feat_list[pidx].cuda()
                            encoder_feat_sv = pl_generator.sv_group(encoder_feat_dense, sv_info)

                            ori_coords = pl_generator.sv_group(
                                batch["o_coords"][pidx][0].cuda(), sv_info
                            )

                            mid_gt_sv = pl_generator.sv_group_label(
                                mid_gt, sv_info
                            ).max(1)[1]

                            if AGPO_SEED_SOURCE == "clean_bank":

                                sv_gt, seed_valid_sv = _build_agpo_sv_gt_clean_bank(mid_gt_sv, sv_info)

                            with torch.no_grad():
                                _empty_cache()

                                if idx!= 0 :

                                    if sur_sv_feature_list[pidx] is None or sur_sv_feature_coords_list[pidx] is None:

                                        sv_prob_curr = torch.softmax(sv_prob, dim=1)
                                        max_Q_orig, pseudo_label_orig = sv_prob_curr.max(dim=1)
                                        trust_mask = _get_class_balanced_trust_mask(
                                            sv_prob_curr, pseudo_label_orig,
                                            data.N_CLASSES, MINORITY_CLASS_INDICES,
                                            sv_prob_curr.device
                                        )
                                        trust_svm = torch.nonzero(trust_mask).view(-1)
                                        sur_sv_feature = mean_features
                                        sur_sv_feature_coords = ori_coords
                                        sur_sv_gt = torch.eye(data.N_CLASSES, device=ori_coords.device)[pseudo_label_orig]
                                        sv_prob_updated = _train_probability_rows(sv_prob_curr)
                                        sm_index = torch.arange(sv_prob_curr.shape[0], device=ori_coords.device)
                                        uw = None
                                    else:
                                        al_sur_sv_coords = pl_generator.alginment(
                                            sur_sv_feature_coords_list[pidx].cuda(),
                                            [poses[0][pidx], poses[1][pidx]],
                                        )
                                        if SCENE_FLOW_ENABLED:
                                            _prev_fkey = sur_sv_frame_key_list[pidx]
                                            if _prev_fkey is None:
                                                pred_flows = None
                                            else:
                                                pred_flows = _resolve_pred_flows(
                                                    model,
                                                    ori_coords,
                                                    al_sur_sv_coords,
                                                    seq_idx,
                                                    f_idx,
                                                    _prev_fkey,
                                                )
                                        else:
                                            pred_flows = None
                                        (
                                            trust_svm,
                                            sur_sv_feature,
                                            sur_sv_feature_coords,
                                            sur_sv_gt,
                                            uw,
                                            sv_prob_updated,
                                            sm_index
                                        ) = pl_generator(
                                            sur_sv_feature_list[pidx].cuda(),
                                            sur_sv_feature_coords_list[pidx].cuda(),
                                            sur_sv_gt_list[pidx].cuda(),
                                            sv_prob,
                                            mean_features,
                                            ori_coords,
                                            [poses[0][pidx], poses[1][pidx]],
                                            sv_gt,
                                            pred_flows,
                                            lgs[pidx],
                                            val=True,
                                            tmp_flag=True if epoch else False,
                                            rev=batch["re"][pidx],
                                            dynamic_mask=None,
                                            hist_prob=(sur_sv_prob_list[pidx].cuda() if sur_sv_prob_list[pidx] is not None else None),

                                        )

                                    lgs[pidx] = sm_index.shape[0]

                                else:
                                    lgs[pidx] = (
                                        mid_gt_sv != 0
                                    ).sum()
                                    get_index = torch.nonzero(mid_gt_sv != 0).flatten()
                                    (
                                        trust_svm,
                                        sur_sv_feature,
                                        sur_sv_feature_coords,
                                        sur_sv_gt,
                                        uw,
                                        sv_prob_updated,
                                        sm_index
                                    ) = (
                                        get_index,
                                        mean_features,
                                        ori_coords,
                                        sv_prob.max(1)[1],
                                        None,
                                        torch.softmax(sv_prob, dim=1),
                                        get_index,
                                    )

                                    sv_prob_updated[get_index] = torch.eye(20)[mid_gt_sv[get_index].flatten().cpu()].cuda()
                                    ini_mean_features[pidx] = mean_features[mid_gt_sv != 0].detach_().cpu()
                                    ini_ori_coords[pidx] = ori_coords[mid_gt_sv != 0].detach_().cpu()
                                    ini_mid_gt_sv[pidx] = mid_gt_sv[mid_gt_sv != 0].detach_().cpu()

                                    ini_encoder_feat_list[pidx] = encoder_feat_sv[mid_gt_sv != 0].detach_().cpu()

                                    lgs[pidx] = sm_index.shape[0]

                                    sur_sv_feature_list[pidx] = mean_features.detach().cpu()
                                    sur_sv_feature_coords_list[pidx] = ori_coords.detach().cpu()
                                    sur_sv_gt_list[pidx] = sv_prob.max(1)[1].detach().cpu()
                                    sur_sv_encoder_feat_list[pidx] = encoder_feat_sv.detach().cpu()
                                    sur_sv_frame_key_list[pidx] = str(f_idx)

                                    pass

                            sur_sv_prob_list[pidx] = _train_probability_rows(sv_prob_updated).detach().cpu()
                            label_sv = sv_prob.max(1)

                            o_start_idx = start_idx
                            start_idx += batch["reverse_index"][pidx][0].shape[0]
                            sv_prob_p = torch.nonzero(torch.softmax(sv_prob, dim=1).max(1)[0] > 0.95)

                            label_trust_sv = (sv_prob_updated)[trust_svm.flatten()].max(1)[1]
                            sv_gt_trust = sv_gt.max(dim=1)[1][trust_svm.flatten()]

                            _feat_for_hist = (
                                sur_sv_feature
                                if (
                                    "sur_sv_feature" in locals()
                                    and sur_sv_feature is not None
                                    and sur_sv_feature.shape[0] == mean_features.shape[0]
                                )
                                else mean_features
                            )
                            sm_mean_features[pidx] = _feat_for_hist[sm_index].detach().cpu()
                            sm_ori_coords[pidx] = ori_coords[sm_index].detach().cpu()
                            sm_mid_gt_sv[pidx] = (sv_prob_updated)[sm_index].max(1)[1].detach().cpu()
                            sm_sv_prob[pidx] = (sv_prob_updated)[sm_index].detach().cpu()

                            sm_encoder_feat_list[pidx] = encoder_feat_sv[sm_index].detach_().cpu()

                            if sur_sv_feature.shape[0] > UPDATE_SV_CAP:

                                sample_idx = torch.randperm(sur_sv_feature.shape[0])[:UPDATE_SV_SAMPLE].long()

                                tmp1= torch.zeros([sur_sv_feature.shape[0]],dtype=torch.bool)

                                tmp1[sample_idx] = True

                                tmp1[sm_index] = False

                                (
                                    sur_sv_feature_list[pidx],
                                    sur_sv_feature_coords_list[pidx],
                                    sur_sv_gt_list[pidx],
                                ) = (
                                    torch.clone(sur_sv_feature[tmp1]).cpu(),
                                    torch.clone(sur_sv_feature_coords[tmp1]).cpu(),
                                    torch.clone(sur_sv_gt[tmp1]).cpu(),
                                )
                                sur_sv_prob_list[pidx] = torch.clone(
                                    sur_sv_prob_list[pidx][tmp1]
                                ).cpu()

                                sur_sv_encoder_feat_list[pidx] = torch.clone(encoder_feat_sv[tmp1].cpu())
                            else:
                                (
                                    sur_sv_feature_list[pidx],
                                    sur_sv_feature_coords_list[pidx],
                                    sur_sv_gt_list[pidx],
                                ) = (
                                    torch.clone(sur_sv_feature).cpu(),
                                    torch.clone(sur_sv_feature_coords).cpu(),
                                    torch.clone(sur_sv_gt).cpu(),
                                )
                                sur_sv_prob_list[pidx] = torch.clone(sur_sv_prob_list[pidx]).cpu()

                                sur_sv_encoder_feat_list[pidx] = torch.clone(encoder_feat_sv.cpu())

                            sur_sv_feature_list[pidx] = torch.cat([
                                sm_mean_features[pidx],
                                sur_sv_feature_list[pidx]
                            ], dim=0)
                            sur_sv_prob_list[pidx] = torch.cat([
                                sm_sv_prob[pidx],
                                sur_sv_prob_list[pidx],
                            ], dim=0)

                            sur_sv_encoder_feat_list[pidx] = torch.cat([
                                sm_encoder_feat_list[pidx],
                                sur_sv_encoder_feat_list[pidx]
                            ], dim=0)
                            sur_sv_feature_coords_list[pidx] = torch.cat([
                                sm_ori_coords[pidx],
                                sur_sv_feature_coords_list[pidx]
                            ], dim=0)

                            sm_gt = sm_mid_gt_sv[pidx]
                            sur_gt = sur_sv_gt_list[pidx]

                            if sm_gt is not None:
                                if sm_gt.dim() > 1:
                                    sm_gt = sm_gt.flatten()
                                elif sm_gt.dim() == 0:
                                    sm_gt = sm_gt.unsqueeze(0)

                            if sur_gt is not None:
                                if sur_gt.dim() > 1:
                                    if sur_gt.shape[-1] == getattr(data, "N_CLASSES", 20):
                                        sur_gt = sur_gt.argmax(dim=-1)
                                    sur_gt = sur_gt.flatten()
                                elif sur_gt.dim() == 0:
                                    sur_gt = sur_gt.unsqueeze(0)

                            if sm_gt is not None and sur_gt is not None:
                                sur_sv_gt_list[pidx] = torch.cat([sm_gt, sur_gt], dim=0)
                            elif sm_gt is not None:
                                sur_sv_gt_list[pidx] = sm_gt
                            elif sur_gt is not None:
                                sur_sv_gt_list[pidx] = sur_gt
                            sur_sv_frame_key_list[pidx] = str(f_idx)

                            if not len(trust_svm):
                                continue

                            if AGPO_SEED_SOURCE == "clean_bank":

                                sv_gt, seed_valid_sv = _build_agpo_sv_gt_clean_bank(mid_gt_sv, sv_info)

                            trust_for_seed = trust_svm.view(-1).long()
                            seed_valid_trust = seed_valid_sv[trust_for_seed]
                            valid_seed_pred = label_trust_sv[seed_valid_trust]
                            valid_seed_ref = sv_gt_trust[seed_valid_trust]
                            valid_seed_n = int(seed_valid_trust.sum().item())
                            if valid_seed_n:
                                counts_t += valid_seed_n
                                counts_a += (valid_seed_ref == valid_seed_pred).sum().item()
                                if is_seed_frame:
                                    counts_seed_t += valid_seed_n
                                    counts_seed_a += (valid_seed_ref == valid_seed_pred).sum().item()
                                else:
                                    counts_prop_t += valid_seed_n
                                    counts_prop_a += (valid_seed_ref == valid_seed_pred).sum().item()
                                evealer_up.addBatch(valid_seed_pred.cpu(), valid_seed_ref.cpu())

                            trust_flat = trust_svm.view(-1).long()
                            protected_sv_set = set(int(_x) for _x in sv_info[3])

                            out_mid_full = np.hstack(

                                [
                                    trust_flat.cpu().numpy().reshape(-1, 1),
                                    label_trust_sv.view(-1, 1).cpu().numpy(),
                                ]
                            )
                            p_idx_arr = np.asarray(sv_info[3], dtype=np.int64)
                            out_mid_idx = np.logical_not(
                                np.isin(out_mid_full[:, 0], p_idx_arr)
                            )
                            out_mid = (
                                out_mid_full[out_mid_idx]
                                if out_mid_idx.any()
                                else np.zeros((0, 2), dtype=np.int64)
                            )
                            seed_floor_gate = np.full(
                                (out_mid.shape[0],), SEED_BANK_DYNAMIC_FLOOR,
                                dtype=np.float64,
                            )

                            _dev = sv_prob.device
                            _N = int(sv_prob.shape[0])
                            _tau = float(pl_generator.tau)
                            Qu, lab_all, pred_conf_all, beta_i, beta_c = (
                                _seed_bank_qu_and_beta_per_sv(
                                    sv_prob, sv_prob_updated, data.N_CLASSES, _tau
                                )
                            )

                            _beta_c_from_qu = None
                            _Q_orig_for_dump = None
                            if out_mid.shape[0] > 0:
                                idx_sv = (
                                    torch.from_numpy(out_mid[:, 0].astype(np.int64))
                                    .to(_dev)
                                    .clamp(0, _N - 1)
                                )
                                lab_row = (
                                    torch.from_numpy(out_mid[:, 1].astype(np.int64))
                                    .to(_dev)
                                    .clamp(0, data.N_CLASSES - 1)
                                )
                                conf_gate = (
                                    Qu[idx_sv, lab_row].detach().cpu().numpy().reshape(-1)
                                )
                                beta_gate = beta_i[idx_sv].detach().cpu().numpy().reshape(
                                    -1
                                )
                            else:
                                conf_gate = np.zeros((0,), dtype=np.float64)
                                beta_gate = np.zeros((0,), dtype=np.float64)

                            trust_mask = torch.zeros(_N, dtype=torch.bool, device=_dev)
                            trust_mask[trust_flat.clamp(min=0, max=_N - 1)] = True
                            prot = torch.zeros(_N, dtype=torch.bool, device=_dev)
                            if len(sv_info[3]):
                                pi = torch.tensor(
                                    [int(x) for x in sv_info[3]],
                                    dtype=torch.long,
                                    device=_dev,
                                ).clamp(0, _N - 1)
                                prot[pi] = True
                            dynamic_ok = (lab_all != 0) & (pred_conf_all >= beta_i)

                            if GRAPH_CONSENSUS_ONLY:
                                extra_mask = torch.zeros_like(dynamic_ok)
                            else:
                                extra_mask = dynamic_ok & (~trust_mask) & (~prot)

                            extra_j = torch.nonzero(extra_mask, as_tuple=False).view(-1)
                            if extra_j.numel() > 0:
                                extra_rows_np = (
                                    torch.stack(
                                        [extra_j.long(), lab_all[extra_j]], dim=1
                                    )
                                    .cpu()
                                    .numpy()
                                    .astype(np.int64)
                                )
                                _extra_conf_vec = pred_conf_all.clone()
                                _extra_beta_vec = beta_i.clone()
                            else:
                                extra_rows_np = np.zeros((0, 2), dtype=np.int64)
                                extra_conf_np = np.zeros((0,), dtype=np.float64)
                                extra_beta_np = np.zeros((0,), dtype=np.float64)
                                extra_floor_np = np.zeros((0,), dtype=np.float64)

                            inject_mask = torch.zeros_like(dynamic_ok)
                            expand_j = torch.nonzero(
                                inject_mask & (~dynamic_ok), as_tuple=False
                            ).view(-1)
                            if expand_j.numel() > 0:
                                expand_rows_np = (
                                    torch.stack(
                                        [expand_j.long(), lab_all[expand_j]], dim=1
                                    )
                                    .cpu()
                                    .numpy()
                                    .astype(np.int64)
                                )
                                expand_conf_np = (
                                    pred_conf_all[expand_j].detach().cpu().numpy()
                                )
                                expand_beta_np = (
                                    beta_i[expand_j].detach().cpu().numpy()
                                )
                                if out_mid.shape[0] == 0:
                                    out_mid = expand_rows_np
                                    conf_gate = expand_conf_np
                                    beta_gate = expand_beta_np
                                    seed_floor_gate = np.full(
                                        (expand_rows_np.shape[0],),
                                        SEED_BANK_DYNAMIC_FLOOR,
                                        dtype=np.float64,
                                    )
                                else:
                                    out_mid = np.vstack([out_mid, expand_rows_np])
                                    conf_gate = np.concatenate([conf_gate, expand_conf_np])
                                    beta_gate = np.concatenate([beta_gate, expand_beta_np])
                                    seed_floor_gate = np.concatenate([
                                        seed_floor_gate,
                                        np.full(
                                            (expand_rows_np.shape[0],),
                                            SEED_BANK_DYNAMIC_FLOOR,
                                            dtype=np.float64,
                                        ),
                                    ])

                            out_dir = os.path.join(
                                mid_data_base,
                                data_train.mid_data_format.format(seq_idx, f_idx),
                            )
                            if out_mid.shape[0] > 0:
                                if os.path.exists(out_dir):
                                    os.remove(out_dir)
                                _save_mid_npy(out_dir, out_mid)
                            elif os.path.isfile(out_dir):
                                os.remove(out_dir)

                            if SEED_BANK_ENABLED:
                                bank_path = os.path.join(
                                    seed_bank_base,
                                    data_train.mid_data_format.format(
                                        seq_idx, f_idx
                                    ),
                                )
                                _bank_rows_arg = out_mid
                                _bank_conf_arg = conf_gate
                                _bank_beta_arg = beta_gate
                                _bank_floor_arg = seed_floor_gate
                                _merge_seed_bank_file(
                                    bank_path,
                                    _bank_rows_arg,
                                    _bank_conf_arg,
                                    _bank_beta_arg,
                                    sv_info[3],
                                    SEED_BANK_VOTES_NEW,
                                    SEED_BANK_VOTES_RELABEL,
                                    SEED_BANK_MIN_CONF,
                                    SEED_BANK_DYNAMIC_FLOOR,
                                    extra_rows=extra_rows_np,
                                    extra_conf=extra_conf_np,
                                    extra_beta=extra_beta_np,
                                    candidate_floor=_bank_floor_arg,
                                    extra_floor=extra_floor_np,
                                    epoch=epoch,
                                )

                        pbar.set_postfix(
                            {
                                "TaccGT": _fmt_acc_ratio(counts_gt_a, counts_gt_t),
                                "TaccSelf": _fmt_acc_ratio(counts_a, counts_t),
                                "SeedAcc": _fmt_acc_ratio(counts_seed_a, counts_seed_t),
                                "PropAcc": _fmt_acc_ratio(counts_prop_a, counts_prop_t),
                                "SeedN": int(counts_seed_t),
                                "PropN": int(counts_prop_t),
                            }
                        )
                        pbar.update(1)
                        update_steps += 1
                        _maybe_warn_tacc_na()

                        if FAST_MODE and update_steps >= MAX_UPDATE_STEPS:
                            break

                        if (update_steps % 50) == 0:
                            if counts_prop_t == 0:
                                print(
                                    f"[UPDATE CHECK] epoch={epoch} step={update_steps}: PropN=0. "
                                    f"the propagation branch produced no confident pseudo-labels (gate too strict / matching failed / bad data)."
                                )
                            elif counts_prop_t > 2000 and (counts_prop_a / counts_prop_t) > 0.999:
                                print(
                                    f"[UPDATE CHECK] epoch={epoch} step={update_steps}: PropAcc≈1.0 (PropN={counts_prop_t}). "
                                    f"if this persists, check whether GT or seed one-hot rows are used as propagated pseudo-labels."
                                )
                        del batch
                        gc.collect()
                        _empty_cache()
                        _update_last_progress_t = time.time()
                    if FAST_MODE and update_steps >= MAX_UPDATE_STEPS:
                        break

                    now_t = time.time()
                    if now_t - _update_last_progress_t >= update_no_progress_warn_s:
                        print(
                            f"[UPDATE WARNING] epoch={epoch} outer_i={i} "
                            f"no pbar progress for {now_t - _update_last_progress_t:.1f}s. "
                            f"Likely stuck/slow in dataloader or heavy compute."
                        )
                print(
                    f"[UPDATE DONE] epoch={epoch} steps={update_steps} "
                    f"skip_heavy={skip_heavy_frames} total_steps={total_steps}"
                )
                if POST_UPDATE_CKPT_DIR:
                    try:
                        import shutil as _shutil_ckpt

                        _ckpt = POST_UPDATE_CKPT_DIR
                        if "{epoch}" in _ckpt:
                            _ckpt = _ckpt.format(epoch=int(epoch))
                        _ckpt = os.path.abspath(_ckpt)
                        os.makedirs(_ckpt, exist_ok=True)
                        _mid_dst = os.path.join(_ckpt, "mid_stage_SPP")
                        _seed_dst = os.path.join(_ckpt, "seed_bank")
                        if os.path.isdir(_mid_dst):
                            _shutil_ckpt.rmtree(_mid_dst)
                        if os.path.isdir(_seed_dst):
                            _shutil_ckpt.rmtree(_seed_dst)
                        if os.path.isdir(mid_data_base):
                            _shutil_ckpt.copytree(mid_data_base, _mid_dst)
                        if SEED_BANK_ENABLED and os.path.isdir(seed_bank_base):
                            _shutil_ckpt.copytree(seed_bank_base, _seed_dst)
                        _meta = {
                            "epoch": int(epoch),
                            "steps": int(update_steps),
                            "mid": mid_data_base,
                            "seed_bank": seed_bank_base,
                            "ckpt_dir": _ckpt,
                        }
                        with open(
                            os.path.join(_ckpt, "UPDATE_DONE.json"), "w", encoding="utf-8"
                        ) as _mf:
                            json.dump(_meta, _mf, ensure_ascii=False, indent=2)
                        print(
                            "[POST_UPDATE_CKPT] saved mid+seed -> {} (delete after val OK)".format(
                                _ckpt
                            ),
                            flush=True,
                        )
                    except Exception as _ckpt_exc:
                        print(
                            "[POST_UPDATE_CKPT] failed:", _ckpt_exc, flush=True
                        )
                if TEMPORAL_GATE_ENABLED:
                    _ts = dict(_TEMPORAL_STATS)
                    if _ts.get("hard_gt_n"):
                        _ts["hard_gt_acc"] = round(
                            float(_ts["hard_gt_correct"]) / float(_ts["hard_gt_n"]), 4
                        )
                    if _ts.get("soft_gt_n"):
                        _ts["soft_gt_acc"] = round(
                            float(_ts["soft_gt_correct"]) / float(_ts["soft_gt_n"]), 4
                        )
                    print("[temporal-gate] " + json.dumps(_ts, sort_keys=True))

        _gt_acc = float(counts_gt_a / counts_gt_t) if counts_gt_t else float("nan")
        logs[str(epoch)]["update_acc"] = _gt_acc
        logs[str(epoch)]["update_acc_gt"] = _gt_acc
        logs[str(epoch)]["update_acc_self"] = (
            float(counts_a / counts_t) if counts_t else float("nan")
        )
        logs[str(epoch)]["activated_gt_precision"] = _gt_acc
        logs[str(epoch)]["activated_gt_count"] = int(counts_gt_t)
        logs[str(epoch)]["activated_gt_correct"] = int(counts_gt_a)
        logs[str(epoch)]["activated_gt_by_class_count"] = counts_gt_by_class_t.tolist()
        logs[str(epoch)]["activated_gt_by_class_correct"] = counts_gt_by_class_a.tolist()
        logs[str(epoch)]["seed_gt_accuracy"] = (
            float(counts_seed_gt_a / counts_seed_gt_t) if counts_seed_gt_t else float("nan")
        )
        logs[str(epoch)]["prop_gt_accuracy"] = (
            float(counts_prop_gt_a / counts_prop_gt_t) if counts_prop_gt_t else float("nan")
        )
        logs[str(epoch)]["activated_gt_count_seed"] = int(counts_seed_gt_t)
        logs[str(epoch)]["activated_gt_count_prop"] = int(counts_prop_gt_t)

        json.dump(logs, open(logs_dir, "w"))
        torch.multiprocessing.set_sharing_strategy('file_descriptor')
        if SCENE_FLOW_ENABLED:
            print(
                "[UPDATE] scene_flow_offline stats={}".format(_SCENE_FLOW_OFFLINE_STATS),
                flush=True,
            )
        _set_pipeline_phase("IDLE")

    if train_first and not EVAL_ONLY:
        _set_pipeline_phase("TRAIN")
        unet.train()

        pl_generator.eval()
        pl_generator_f.eval()
        print(
            "[TRAIN] role=network | reads mid | CE + SG/CG aux | "
            "CG_TARGET/SG_PARTICIPATION affect this phase only | mid write forbidden",
            flush=True,
        )
        _empty_cache()
        torch.cuda.ipc_collect()

        train_loss = 0
        train_ce_loss = 0
        train_sg_loss = 0
        train_cg_loss = 0
        train_proto_loss = 0
        counts = 0

        _train_bs = max(1, int(getattr(data_train, "batch_size", 1) or 1))
        sur_sv_feature_list = [None] * _train_bs
        sur_sv_feature_coords_list = [None] * _train_bs
        lgs = [None] * _train_bs
        sm_mean_features = [None] * _train_bs
        sm_ori_coords = [None] * _train_bs
        poses = []
        train_total_steps = len(data_train) // data_train.batch_size
        if MAX_TRAIN_STEPS:
            train_total_steps = min(train_total_steps, MAX_TRAIN_STEPS)
        with tqdm.tqdm(total=train_total_steps) as pbar:
            time_s = time.time()
            for i, batch in enumerate(data_train.get_data_loader()):
                if MAX_TRAIN_STEPS and i >= MAX_TRAIN_STEPS:
                    print(
                        "[BENCH] train step cap reached: i={} MAX_TRAIN_STEPS={}".format(
                            i, MAX_TRAIN_STEPS
                        )
                    )
                    break

                for idx, pos in enumerate(range(1,  data_train.window_size + 1)):
                    _empty_cache()
                    optimizer.zero_grad()
                    start = pos - 1
                    end = pos
                    locs = batch["x"][0][end]
                    feats = batch["x"][1][end]
                    y = batch["y"][end].to(device)
                    if not i:
                        poses = batch["poses"][start : end + 1]
                        poses = [torch.from_numpy(pose).cuda() for pose in poses]
                    else:
                        poses.pop(0)

                        poses.append(torch.from_numpy(batch["poses"][0]))

                    x = ME.SparseTensor(feats.float(), coordinates=locs, device=device)

                    predictions, mid_features, _ = unet(x,)

                    n_p = [
                        predictions.F[predictions.C[:, 0] == pidx][
                            batch["reverse_index"][pidx][pos]
                        ]
                        for pidx in range(predictions.C[:, 0].max() + 1)
                    ]
                    mid_f = [
                        mid_features.F[predictions.C[:, 0] == pidx][
                            batch["reverse_index"][pidx][0]
                        ]
                        for pidx in range(mid_features.C[:, 0].max() + 1)
                    ]
                    start_idx = 0
                    loss_sg_total = 0
                    loss_cg_total = 0
                    proto_feat_chunks = []
                    proto_label_chunks = []
                    aux_scale = _aux_loss_scale(epoch)
                    _nb = int(predictions.C[:, 0].max().item()) + 1
                    if _nb > len(lgs):
                        _extra = _nb - len(lgs)
                        sur_sv_feature_list.extend([None] * _extra)
                        sur_sv_feature_coords_list.extend([None] * _extra)
                        lgs.extend([None] * _extra)
                        sm_mean_features.extend([None] * _extra)
                        sm_ori_coords.extend([None] * _extra)
                    for pidx in range(_nb):
                        _empty_cache()

                        single_pre = n_p[pidx]

                        mid_feature = mid_f[pidx]
                        mid_gt = y[
                                 start_idx: start_idx
                                            + batch["reverse_index"][pidx][0].shape[0]
                                 ]
                        mid_coord = batch
                        sv_info = batch["svs"][pidx]
                        mid_sv = batch["mid_sv"][pidx]

                        sv_info = [
                            [torch.tensor(sub_item) for sub_item in batch if isinstance(sub_item, np.ndarray)]
                            for batch in sv_info
                        ][0]

                        sv_info[0] = [sv_info[0].flatten()]
                        sv_info[1] = [sv_info[1].flatten()]
                        sv_info[2] = [sv_info[2].flatten()]

                        sv_prob_logits = pl_generator.sv_group(single_pre, sv_info)

                        mean_features = pl_generator.sv_group(mid_feature, sv_info)

                        ori_coords = pl_generator.sv_group(
                            batch["o_coords"][pidx][0].cuda(), sv_info
                        )
                        mid_gt_sv = pl_generator.sv_group_label(
                            mid_gt, sv_info
                        ).max(1)[1]

                        if aux_scale > 0 and (LAMBDA_SG != 0.0 or LAMBDA_CG != 0.0):
                            if USE_ACTIVATED_AUX_LOSS:
                                loss_sg_i, loss_cg_i = pl_generator.compute_intra_frame_losses_activated(
                                    mean_features, ori_coords, sv_prob_logits, pseudo_labels=mid_gt_sv.detach()
                                )
                            else:
                                loss_sg_i, loss_cg_i = pl_generator.compute_intra_frame_losses(
                                    mean_features, ori_coords, sv_prob_logits, pseudo_labels=mid_gt_sv.detach()
                                )
                            loss_sg_total = loss_sg_total + loss_sg_i
                            loss_cg_total = loss_cg_total + loss_cg_i
                        proto_feat_chunks.append(mean_features)
                        proto_label_chunks.append(mid_gt_sv)

                        _empty_cache()

                        lgs[pidx] = (mid_gt_sv != 0).sum()

                        get_index = torch.nonzero(mid_gt_sv != 0).flatten()

                        sur_sv_feature, sur_sv_feature_coords = mean_features, ori_coords
                        sm_index = get_index
                        pass
                        o_start_idx = start_idx
                        start_idx += batch["reverse_index"][pidx][0].shape[0]

                        sm_mean_features[pidx] = mean_features[sm_index].detach_().cpu()
                        sm_ori_coords[pidx] = ori_coords[sm_index].detach_().cpu()

                        if sur_sv_feature.shape[0] > TRAIN_SV_CAP:

                            sample_idx = torch.randperm(sur_sv_feature.shape[0])[:TRAIN_SV_CAP].long()

                            tmp1 = torch.zeros([sur_sv_feature.shape[0]], dtype=torch.bool)

                            tmp1[sample_idx] = True

                            tmp1[sm_index] = False

                            sur_sv_feature_list[pidx] = sur_sv_feature[tmp1].detach().cpu()
                            sur_sv_feature_coords_list[pidx] = sur_sv_feature_coords[tmp1].detach().cpu()
                        else:
                            sur_sv_feature_list[pidx] = sur_sv_feature.detach().cpu()
                            sur_sv_feature_coords_list[pidx] = sur_sv_feature_coords.detach().cpu()

                        sur_sv_feature_list[pidx] = torch.cat([
                            sm_mean_features[pidx],
                            sur_sv_feature_list[pidx]
                        ], dim=0)
                        sur_sv_feature_coords_list[pidx] = torch.cat([
                            sm_ori_coords[pidx],
                            sur_sv_feature_coords_list[pidx]
                        ], dim=0)

                    if _nb > 0:
                        _n_hsag = max(1, int(getattr(pl_generator, "hsag_iterations", 2) or 2))
                        _aux_den = float(_nb * _n_hsag)
                        if torch.is_tensor(loss_sg_total) or float(loss_sg_total) != 0.0:
                            loss_sg_total = loss_sg_total / _aux_den
                        if torch.is_tensor(loss_cg_total) or float(loss_cg_total) != 0.0:
                            loss_cg_total = loss_cg_total / _aux_den

                    logits_train = torch.cat(n_p, dim=0)
                    y_flat = y.long().flatten()

                    activated_mask = y_flat != 0
                    if activated_mask.any():
                        ce_loss = criterion(logits_train[activated_mask], y_flat[activated_mask])
                    else:
                        ce_loss = logits_train.sum() * 0.0
                    if proto_feat_chunks:
                        X_proto = torch.cat(proto_feat_chunks, dim=0)
                        y_proto = torch.cat(proto_label_chunks, dim=0)
                        loss_proto = _prototype_contrastive_loss(X_proto, y_proto)
                    else:
                        X_proto = logits_train[:0]
                        y_proto = y_flat[:0]
                        loss_proto = logits_train.sum() * 0.0
                    loss = (
                        ce_loss
                        + aux_scale * (
                            LAMBDA_SG * loss_sg_total
                            + LAMBDA_CG * loss_cg_total
                            + LAMBDA_PROTO * loss_proto
                        )
                    )

                    loss.backward()
                    optimizer.step()
                    if proto_feat_chunks:
                        with torch.no_grad():
                            _prototype_ema_update(X_proto.detach(), y_proto.detach())
                    train_loss += loss.item()
                    train_ce_loss += ce_loss.item()
                    train_sg_loss += float(loss_sg_total.item()) if torch.is_tensor(loss_sg_total) else float(loss_sg_total)
                    train_cg_loss += float(loss_cg_total.item()) if torch.is_tensor(loss_cg_total) else float(loss_cg_total)
                    train_proto_loss += float(loss_proto.item()) if torch.is_tensor(loss_proto) else float(loss_proto)
                    counts += 1
                pbar.set_postfix(
                    {
                        "TLoss": "{0:1.5f}".format(train_loss / counts),
                        "CE": "{0:1.5f}".format(train_ce_loss / counts),
                        "SG": "{0:1.5f}".format(train_sg_loss / counts),
                        "CG": "{0:1.5f}".format(train_cg_loss / counts),
                        "Proto": "{0:1.5f}".format(train_proto_loss / counts),
                    }
                )
                pbar.update(1)
                del batch
                del loss
                del n_p

                _empty_cache()

        print(
            epoch,
            "{:02d} Train loss".format(epoch),
            train_loss / counts,
            "time=",
            time.time() - start,
            "s",
        )
        torch.save(
            unet.state_dict(), os.path.join(log_dir, "net-%09d" % epoch + ".pth")
        )

        torch.save(
            optimizer.state_dict(), os.path.join(log_dir, "optim-%09d" % epoch + ".pth")
        )

        torch.save(
            pl_generator.state_dict(), os.path.join(log_dir, "pl_generator-%09d" % epoch + ".pth")
        )
        _save_prototypes_to_disk(epoch)

        _keep_last = int(config_yaml.get("checkpoint_keep_last", 1) or 1)
        if _keep_last >= 0:
            _min_keep = max(0, int(epoch) - max(0, _keep_last) + 1)
            for _old in range(0, _min_keep):
                for _pat in (
                    "net-%09d.pth",
                    "optim-%09d.pth",
                    "pl_generator-%09d.pth",
                ):
                    _p = os.path.join(log_dir, _pat % _old)
                    if os.path.isfile(_p):
                        try:
                            os.remove(_p)
                        except OSError:
                            pass
                _pp = os.path.join(prototype_dir, "prototypes-%09d.pt" % _old)
                if os.path.isfile(_pp):
                    try:
                        os.remove(_pp)
                    except OSError:
                        pass
        logs[str(epoch)]["TrainLoss"] = float(train_loss / counts)
        logs[str(epoch)]["selection_metric"] = "held_out_val_mIoU"
        logs[str(epoch)]["update_acc_self_used_for_selection"] = False
        json.dump(logs, open(logs_dir, "w"))
        _set_pipeline_phase("IDLE")
    else:
        print("test first")
        train_first = True
    sys.stdout.flush()

    _run_val = (not skip_val) and (VAL_INTERVAL <= 1 or (epoch + 1) % VAL_INTERVAL == 0 or epoch + 1 == training_epochs)
    if STRICT_SUBMISSION_GATE:

        _run_val = True
    if _run_val:
        _set_pipeline_phase("VAL")
        with torch.no_grad():
            unet.eval()

            pl_generator.eval()
            _empty_cache()
            torch.cuda.ipc_collect()

            start = time.time()
            evealer.reset()
            evealer_svrefine.reset()

            val_total_steps = len(data_val) // data_val.batch_size
            if MAX_VAL_STEPS:
                val_total_steps = min(val_total_steps, MAX_VAL_STEPS)
            with tqdm.tqdm(total=val_total_steps) as pbar:
                posses = [0.0]
                min_l = 0
                for i, batch in enumerate(data_val.get_data_loader()):
                    if MAX_VAL_STEPS and i >= MAX_VAL_STEPS:
                        print(
                            "[BENCH] val step cap reached: i={} MAX_VAL_STEPS={}".format(
                                i, MAX_VAL_STEPS
                            )
                        )
                        break
                    _empty_cache()

                    locs = batch["x"][0][1].view(-1, 4)
                    min_c = locs.min(0)[0].view(-1, 4)
                    feats = batch["x"][1][1].view(-1, 1)
                    y = batch["y_all"][1].to(device)
                    x = ME.SparseTensor(
                        feats.float(), coordinates=locs, device=device
                    )

                    predictions, m_f, _ = unet(x,)
                    min_l = min_c

                    n_p = [
                        predictions.F[predictions.C[:, 0] == pidx][
                            batch["reverse_index"][pidx][1]
                        ]
                        for pidx in range(predictions.C[:, 0].max() + 1)
                    ]
                    start_idx = 0
                    for pidx in range(predictions.C[:, 0].max() + 1):
                        single_pre = n_p[pidx]
                        mid_feature = m_f.F[batch["reverse_index"][pidx][1]]
                        sv_info = batch["svs"][pidx][1]

                        y_c = y[
                            start_idx : start_idx
                            + batch["reverse_index"][pidx][1].shape[0]
                        ]
                        start_idx += batch["reverse_index"][pidx][1].shape[0]
                        evealer.addBatch(
                            single_pre.argmax(1).cpu(), y_c.int().squeeze().cpu()
                        )

                    pbar.set_postfix(
                        {
                            "TnIoU": "{0:1.5f}".format(evealer.getIoU()[0]),
                            "uTnIoU": "{0:1.5f}".format(evealer_svrefine.getIoU()[0]),
                        }
                    )
                    pbar.update(1)
            print(
                0,
                "{:02d} Val MegaMulAdd=".format(epoch),
                "time=",
                time.time() - start,
                "s",
            )
            m_iou, iou = evealer.getIoU()
            print("mean IOU", m_iou)
            logs[str(epoch)]["mIoU"] = m_iou
            _best_meta = logs.get("_best_checkpoint", {}) or {}
            _has_valid_best_metric = (
                not STRICT_SUBMISSION_GATE
                or _best_meta.get("selection_metric") == "held_out_val_mIoU"
            )
            _prev_best = (
                float(_best_meta.get("mIoU", -1.0)) if _has_valid_best_metric else -1.0
            )
            if float(m_iou) > _prev_best:
                _best_model_path = os.path.join(log_dir, "net-best.pth")
                _best_pl_path = os.path.join(log_dir, "pl_generator-best.pth")
                torch.save(unet.state_dict(), _best_model_path)
                torch.save(pl_generator.state_dict(), _best_pl_path)
                torch.save(
                    {
                        "prototypes": _class_prototypes.detach().cpu(),
                        "valid": _prototype_valid.detach().cpu(),
                        "epoch": int(epoch),
                    },
                    os.path.join(log_dir, "prototypes-best.pt"),
                )
                logs[str(epoch)]["is_best"] = True
                logs["_best_checkpoint"] = {
                    "epoch": int(epoch),
                    "mIoU": float(m_iou),
                    "selection_metric": "held_out_val_mIoU",
                    "checkpoint": _best_model_path,
                    "pl_generator_checkpoint": _best_pl_path,
                }
                print("[checkpoint] best by validation mIoU ->", _best_model_path)
            else:
                logs[str(epoch)]["is_best"] = False
            tp, fp, fn = evealer.getStats()
            total = tp + fp + fn
            print("classes          IoU")
            print("----------------------------")
            for i in range(data.N_CLASSES):
                label_name = config["labels"][config["learning_map_inv"][i]]
                logs[str(epoch)][
                    "ValData"
                ] += "{0:<14s}: {1:>5.3f}   ({2:>6d}/{3:<6d})".format(
                    label_name, iou[i], tp[i], total[i]
                ) + "\n"
                print(
                    "{0:<14s}: {1:>5.3f}   ({2:>6d}/{3:<6d})".format(
                        label_name, iou[i], tp[i], total[i]
                    )
                )
            json.dump(logs, open(logs_dir, "w"))
        _set_pipeline_phase("IDLE")
        sys.stdout.flush()
    skip_val =False
