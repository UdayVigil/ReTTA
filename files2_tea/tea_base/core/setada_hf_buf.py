from core.optim import setup_optimizer
from core.param import configure_model, collect_params
from core.adazoo.hf_ws_tta_buf import HF_WS_TTA_Buf


def setup_hf_ws_tta_buf(model, cfg, logger):
    model = configure_model(model, ada_param=cfg.MODEL.ADA_PARAM)
    params, param_names = collect_params(
        model, ada_param=cfg.MODEL.ADA_PARAM, logger=logger
    )
    optimizer = setup_optimizer(params, cfg, logger)

    hf_model = HF_WS_TTA_Buf(
        model,
        optimizer,
        steps=cfg.OPTIM.STEPS,
        episodic=cfg.MODEL.EPISODIC,
        burnin=cfg.EBM.BURNIN,
        buffer_size=cfg.EBM.BUFFER_SIZE,
        reinit_freq=cfg.EBM.REINIT_FREQ,
        dwt_levels=cfg.EBM.DWT_LEVELS,
        sgld_steps=cfg.EBM.STEPS,
        sgld_lr=cfg.EBM.SGLD_LR,
        pertub_budget=cfg.EBM.PERTUB_BUDGET,
        base_noise=cfg.EBM.BASE_NOISE,
        conf_threshold=cfg.EBM.CONF_THRESH,
        cosine_threshold=cfg.EBM.COS_THRESH,
        wave=cfg.EBM.WAVE,
        use_gate=cfg.EBM.USE_GATE,
        im_sz=cfg.CORRUPTION.IMG_SIZE,
        n_ch=cfg.CORRUPTION.NUM_CHANNEL,
        logger=logger,
    )

    logger.info("model for adaptation: %s", model)
    logger.info("params for adaptation: %s", param_names)
    logger.info("optimizer for adaptation: %s", optimizer)
    return hf_model
