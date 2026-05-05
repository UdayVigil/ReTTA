"""
setada_hf.py — setup_hf_ws_tta() factory function.

Add the following import to main.py:
    from core.setada_hf import setup_hf_ws_tta

And add this branch in main.py's if/elif chain:
    elif cfg.MODEL.ADAPTATION == "hf_ws_tta":
        logger.info("test-time adaptation: HF-WS-TTA")
        model = setup_hf_ws_tta(base_model, cfg, logger)

Also add to config.py (inside the _C block):
    _C.EBM.BURNIN        = 64
    _C.EBM.DWT_LEVELS    = 3
    _C.EBM.SGLD_LR       = 0.01
    _C.EBM.PERTUB_BUDGET = 0.5
    _C.EBM.BASE_NOISE    = 0.1
    _C.EBM.LCS_WEIGHT    = 1.0
    _C.EBM.CONF_THRESH   = 0.7
    _C.EBM.COS_THRESH    = 0.9
    _C.EBM.WAVE          = 'haar'
    _C.EBM.USE_WAVELET   = True
    _C.EBM.USE_GATE      = True
    _C.EBM.FIXED_NOISE   = False
"""

from core.optim import setup_optimizer
from core.param import configure_model, collect_params
from core.adazoo.hf_ws_tta import HF_WS_TTA


def setup_hf_ws_tta(model, cfg, logger):
    """Wire up HF-WS-TTA. Mirrors setup_energy() in setada.py."""

    model = configure_model(model, ada_param=cfg.MODEL.ADA_PARAM)
    params, param_names = collect_params(
        model, ada_param=cfg.MODEL.ADA_PARAM, logger=logger
    )
    optimizer = setup_optimizer(params, cfg, logger)

    hf_model = HF_WS_TTA(
        model,
        optimizer,
        steps          = cfg.OPTIM.STEPS,
        episodic       = cfg.MODEL.EPISODIC,
        burnin         = cfg.EBM.BURNIN,
        dwt_levels     = cfg.EBM.DWT_LEVELS,
        sgld_steps     = cfg.EBM.STEPS,
        sgld_lr        = cfg.EBM.SGLD_LR,
        pertub_budget  = cfg.EBM.PERTUB_BUDGET,
        base_noise     = cfg.EBM.BASE_NOISE,
        lcs_weight     = cfg.EBM.LCS_WEIGHT,
        conf_threshold = cfg.EBM.CONF_THRESH,
        cosine_threshold = cfg.EBM.COS_THRESH,
        wave           = cfg.EBM.WAVE,
        use_wavelet    = cfg.EBM.USE_WAVELET,
        use_gate       = cfg.EBM.USE_GATE,
        fixed_noise    = cfg.EBM.FIXED_NOISE,
        logger         = logger,
    )

    logger.info(f"model for adaptation: %s", model)
    logger.info(f"params for adaptation: %s", param_names)
    logger.info(f"optimizer for adaptation: %s", optimizer)
    return hf_model
