def actor_input_layout(config, num_obs, gsp_output_size, latent_primary=False):
    if not config['GSP']:
        return 'IC', None
    neighbors = bool(config['NEIGHBORS'])
    broadcast = bool(config.get('BROADCAST', False))
    if neighbors and broadcast:
        raise ValueError("NEIGHBORS and BROADCAST are mutually exclusive")
    arm = 'GSP-N' if neighbors else 'GSP-B' if broadcast else 'GSP-P'
    if config.get('GSP_JEPA_ENABLED', False):
        width = int(config['GSP_ENCODER_DIM'])
    else:
        width = int(gsp_output_size)
    start = 0 if latent_primary else int(num_obs)
    return arm, (start, start + width)
