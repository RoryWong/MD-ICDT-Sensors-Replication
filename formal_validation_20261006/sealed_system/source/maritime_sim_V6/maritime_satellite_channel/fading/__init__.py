# -*- coding: utf-8 -*-
"""
Maritime Satellite Channel Fading Models
海上卫星通信信道衰落模型

This module implements statistical fading models for maritime satellite channels.
本模块实现海上卫星通信信道的统计衰落模型。

Models Implemented / 实现的模型:
    - Loo Model (1985): Lognormal shadowing + Rayleigh multipath
    - Lutz Two-State Model (1991): Good/Bad state Markov switching
    - Sea Surface Reflection: Fresnel coefficients and roughness effects

References / 参考文献:
    [1] C. Loo, "A Statistical Model for a Land Mobile Satellite Link," 
        IEEE Trans. Veh. Technol., vol. VT-34, no. 3, pp. 122-127, Aug. 1985.
    [2] E. Lutz et al., "The Land Mobile Satellite Communication Channel - 
        Recording, Statistics, and Channel Model," IEEE Trans. Veh. Technol., 
        vol. 40, no. 2, pp. 375-386, May 1991.
    [3] Y. Karasawa and T. Shiokawa, "Characteristics of L-band Multipath Fading 
        Due to Sea Surface Reflection," IEEE Trans. Antennas Propag., 
        vol. AP-32, no. 6, pp. 618-623, June 1984.
    [4] 3GPP TR 38.811 V15.4.0, "Study on New Radio (NR) to support non-terrestrial 
        networks," Section 6.7 (Channel models), 2020.
    [5] NASA Reference Publication 1274, "Propagation Effects on Satellite 
        Systems at Frequencies Below 10 GHz," 2nd Ed., 1999.
"""

from .fading_models import (
    # Enums and Data Classes
    FadingModel,
    LooParameters,
    LutzParameters,
    FadingSample,
    TDLTap,
    
    # Fading Model Classes
    LooFadingModel,
    LutzFadingModel,
    
    # Sea Surface Reflection Functions
    calculate_fresnel_reflection,
    calculate_roughness_factor,
    calculate_sea_reflection_multipath,
    
    # Fading Generation Functions
    generate_rice_fading,
    generate_rayleigh_fading,
    generate_ntn_tdl_channel,
    
    # Factory Function
    create_fading_model,
)

__all__ = [
    # Enums and Data Classes
    'FadingModel',
    'LooParameters',
    'LutzParameters',
    'FadingSample',
    'TDLTap',
    
    # Fading Model Classes
    'LooFadingModel',
    'LutzFadingModel',
    
    # Sea Surface Reflection Functions
    'calculate_fresnel_reflection',
    'calculate_roughness_factor',
    'calculate_sea_reflection_multipath',
    
    # Fading Generation Functions
    'generate_rice_fading',
    'generate_rayleigh_fading',
    'generate_ntn_tdl_channel',
    
    # Factory Function
    'create_fading_model',
]
