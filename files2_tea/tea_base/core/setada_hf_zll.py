from core.optim import setup_optimizer
from core.param import configure_model, collect_params
from core.adazoo.hf_ws_tta_zll import HF_WS_TTA_ZLL


def setup_hf_ws_tta_zll(model, cfg, logger):
    model = configure_model(model, ada_param=cfg.MODEL.ADA_PARAM)
    params, param_names = collect_params(
        model, ada_param=cfg.MODEL.ADA_PARAM, logger=logger
    )
    optimizer = setup_optimizer(params, cfg, logger)

    hf_model = HF_WS_TTA_ZLL(
        model,
        optimizer,
        steps=cfg.OPTIM.STEPS,
        episodic=cfg.MODEL.EPISODIC,
        burnin=cfg.EBM.BURNIN,
        chain_steps=list(cfg.EBM.CHAIN_STEPS),
        dwt_levels=cfg.EBM.DWT_LEVELS,
        sgld_lr=cfg.EBM.SGLD_LR,
        base_noise=cfg.EBM.BASE_NOISE,
        seed_noise=cfg.EBM.SEED_NOISE,
        lcs_weight=cfg.EBM.LCS_WEIGHT,
        conf_threshold=cfg.EBM.CONF_THRESH,
        cosine_threshold=cfg.EBM.COS_THRESH,
        wave=cfg.EBM.WAVE,
        use_gate=cfg.EBM.USE_GATE,
        logger=logger,
    )

    logger.info("model for adaptation: %s", model)
    logger.info("params for adaptation: %s", param_names)
    logger.info("optimizer for adaptation: %s", optimizer)
    return hf_model
