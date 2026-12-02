import numpy as np
import pandas as pd
import pvlib
from scipy.interpolate import interp1d
import functools

import pvsim


#cecmods = pvlib.pvsystem.retrieve_sam(path='https://github.com/NREL/SAM/raw/refs/heads/patch/deploy/libraries/CEC%20Modules.csv')
#module_params = cecmods['JA_Solar_JAM78D30_600_MB']

module_params = {'Manufacturer': 'JA Solar', 'Technology': 'Mono-c-Si', 'Bifacial': 1, 'STC': 600.0, 'PTC': 562.8, 'A_c': 2.72,
 'N_s': 13, 'I_sc_ref': 14.03, 'V_oc_ref': 53.5, 'I_mp_ref': 13.25, 'V_mp_ref': 45.3,
 'alpha_sc': 0.0049105, 'beta_oc': -0.132145, 'T_NOCT': 44.86, 'a_ref': 1.9468066810426592,
 'I_L_ref': 14.039238495451023, 'I_o_ref': 1.604937331089704e-11, 'R_s': 0.1551341122383574, 'R_sh_ref': 235.59372926004767,
 'Adjust': 11.327926890145068, 'gamma_pmp': -0.336, 'BIPV': 'N', 'Version': '2026.7.3', 'Date': '6/23/2026', 'N_p': 2
}

module_params['N_s'] = 78  # one half of the module
module_params['N_p'] = 2  # two parallel cell strings
phi = 0.7

   
def sdm(irradiance, temperature):
    N_s = module_params['N_s']
    N_p = module_params['N_p']
    
    sde_args = pvlib.pvsystem.calcparams_cec(
        irradiance,
        temperature,
        alpha_sc=module_params['alpha_sc'],
        a_ref=module_params['a_ref'] / N_s,
        I_L_ref=module_params['I_L_ref'] / N_p,
        I_o_ref=module_params['I_o_ref'] / N_p,
        R_sh_ref=module_params['R_sh_ref'] * N_p / N_s,
        R_s=module_params['R_s'] * N_p / N_s,
        Adjust=module_params['Adjust'],
        #EgRef=params['EgRef'], #1.121,
        #dEgdT=params['dEgdT'], #-0.0002677
    )

    out = pvlib.pvsystem.singlediode(*sde_args)
    return out["p_mp"]


def get_module_ivs(sde_args):
    sde_args_first = [  # module half 1
        arg[:13, :] for arg in sde_args
    ]
    sde_args_second = [  # module half 2
        arg[13:, :] for arg in sde_args
    ]
    I_L_max = np.nanmax(sde_args[0])
    currents = np.linspace(0, I_L_max*1.1, 2000)[np.newaxis, :]
    voltages_first = pvsim.ivmismatch._v_from_i_mismatch(currents, *sde_args_first, neg_v_limit=-15)
    voltages_second = pvsim.ivmismatch._v_from_i_mismatch(currents, *sde_args_second, neg_v_limit=-15)

    return currents, voltages_first*6, voltages_second*6


def get_row_iv(irrad, tcell, configuration):
    N_s = module_params['N_s']
    N_p = module_params['N_p']
    
    sde_args = pvlib.pvsystem.calcparams_cec(
        irrad,
        tcell,
        alpha_sc=module_params['alpha_sc'],
        a_ref=module_params['a_ref'] / N_s,
        I_L_ref=module_params['I_L_ref'] / N_p,
        I_o_ref=module_params['I_o_ref'] / N_p,
        R_sh_ref=module_params['R_sh_ref'] * N_p / N_s,
        R_s=module_params['R_s'] * N_p / N_s,
        Adjust=module_params['Adjust'],
        #EgRef=params['EgRef'], #1.121,
        #dEgdT=params['dEgdT'], #-0.0002677
    )
    sde_args_first = [  # string 1
        arg[:26, :] for arg in sde_args
    ]
    i1, v11, v12 = get_module_ivs(sde_args_first)
    if configuration == "2P":
        sde_args_second = [  # string 2
            arg[26:, :] for arg in sde_args
        ]
        i2, v21, v22 = get_module_ivs(sde_args_second)

    n_times = sde_args[0].shape[1]
    pmp = np.empty(n_times)
    for idx in range(n_times):
        v11_idx = v11[idx, :]
        v12_idx = v12[idx, :]
        f11 = interp1d(v11_idx, i1[0], kind='linear', fill_value='extrapolate')
        f12 = interp1d(v12_idx, i1[0], kind='linear', fill_value='extrapolate')

        if configuration == "2P":
            v21_idx = v21[idx, :]
            v22_idx = v22[idx, :]
            f21 = interp1d(v21_idx, i2[0], kind='linear', fill_value='extrapolate')
            f22 = interp1d(v22_idx, i2[0], kind='linear', fill_value='extrapolate')
            vmaxes = [v11_idx[0], v12_idx[0], v21_idx[0], v22_idx[0]]
        else:
            vmaxes = [v11_idx[0], v12_idx[0]]

        v = np.linspace(0, np.max(vmaxes), 2000)
        
        if configuration == "2P":
            i = f11(v) + f12(v) + f21(v) + f22(v)
        else:
            i = f11(v) + f12(v)

        p = i * v
        pmp[idx] = np.nanmax(p)

    return pmp * 20


def run_sim(ghi, dni, dhi, temp_air, solar_zenith, solar_azimuth,
            tracker_theta, gcr, configuration, n_ar=None, height=None):
    """
    Run the PV performance model.

    Parameters
    ----------
    ghi : pd.Series
        Global Horizontal Irradiance. [W/m^2]
    dni : pd.Series
        Direct Normal Irradiance. [W/m^2]
    dhi : pd.Series
        Diffuse Horizontal Irradiance. [W/m^2]
    temp_air : pd.Series
        Ambient air temperature. [degrees C]
    solar_zenith : pd.Series
        Refraction-corrected solar zenith angle. [degrees]
    solar_azimuth : pd.Series
        Solar azimuth angle. [degrees]
    tracker_theta : pd.Series
        Tracker position. [degrees]
    gcr : float
        Ground coverage ratio. [unitless]
    configuration : str
        Either "1P" or "2P".  todo
    n_ar : float, optional
        The refractive index of an optional anti-reflective coating.
        [unitless]
    height : float, optional
        Height of the tracker torque tube off the ground.
        If not specified, defaults to 1.5 for 1P and 3 for 2P. [m]

    Returns
    -------
    output : pd.DataFrame
        A dataframe with many columns.
    """
    chunks = [ghi.index.month == month for month in range(1, 13)]
    outs = []
    for i, chunk in enumerate(chunks):
        if chunk.any():
            out = _run_sim(ghi.loc[chunk], dni.loc[chunk], dhi.loc[chunk], temp_air.loc[chunk],
                           solar_zenith.loc[chunk], solar_azimuth.loc[chunk], tracker_theta.loc[chunk],
                           gcr, configuration, n_ar=n_ar, height=height)
            outs.append(out)
    return pd.concat(outs)


def _run_sim(ghi, dni, dhi, temp_air, solar_zenith, solar_azimuth,
             tracker_theta, gcr, configuration, n_ar, height=None):

    dniet = pvlib.irradiance.get_extra_radiation(ghi.index)
    am = pvlib.atmosphere.get_relative_airmass(solar_zenith)
    
    if configuration == "2P":
        collector_width = 2.465 * 2  # times 2 for two in portrait
        if height is None:
            height = 3
    elif configuration == "1P":
        collector_width = 2.465
        if height is None:
            height = 1.5
    else:
        raise

    pitch = collector_width / gcr
    
    surface = pvlib.tracking.calc_surface_orientation(tracker_theta, axis_tilt=0, axis_azimuth=180)
    
    n_segments = 26 if configuration == "1P" else 26*2
    irrad = pvlib.bifacial.ants2d.get_irradiance(
        tracker_rotation=tracker_theta,
        axis_azimuth=180,
        solar_zenith=solar_zenith,
        solar_azimuth=solar_azimuth,
        gcr=gcr, height=height, pitch=pitch,
        ghi=ghi, dhi=dhi, dni=dni,
        albedo=0.2, dni_extra=dniet, airmass=am,
        row_segments=n_segments, ground_segments=5,
    )

    poa_front = irrad["poa_front"]
    poa_back = irrad["poa_back"]
    poa_inc = poa_front + poa_back

    aoi = pvlib.irradiance.aoi(surface["surface_tilt"], surface["surface_azimuth"], solar_zenith, solar_azimuth)
    iam = pvlib.iam.physical(aoi, n_ar=n_ar)
    iam = iam.values[np.newaxis, :]

    # Diffuse IAM lookups
    iam_surface_tilts = np.arange(0, 70.01, 1)
    iam_lookup_front = pvlib.iam.marion_diffuse(model="physical", n_ar=n_ar, surface_tilt=iam_surface_tilts)
    iam_lookup_back = {
        "sky": iam_lookup_front["ground"],
        "ground": iam_lookup_front["sky"],
        "horizon": iam_lookup_front["horizon"],
    }
    
    surface_tilt = surface["surface_tilt"]
    iam_sky_front = np.interp(surface_tilt, iam_surface_tilts, iam_lookup_front["sky"])[np.newaxis, :]
    iam_ground_front = np.interp(surface_tilt, iam_surface_tilts, iam_lookup_front["ground"])[np.newaxis, :]
    iam_sky_back = np.interp(surface_tilt, iam_surface_tilts, iam_lookup_back["sky"])[np.newaxis, :]
    iam_ground_back = np.interp(surface_tilt, iam_surface_tilts, iam_lookup_back["ground"])[np.newaxis, :]

    poa_eff = (
        iam * irrad['poa_front_direct'] +
        iam_sky_front * irrad["poa_front_sky_diffuse"] +
        iam_ground_front * irrad["poa_front_ground_diffuse"] +
        phi * (
            iam_sky_back * irrad["poa_back_sky_diffuse"] +
            iam_ground_back * irrad["poa_back_ground_diffuse"]
        )
    )
    
    tamb = temp_air.values  # need numpy for broadcasting
    tcell = pvlib.temperature.faiman(poa_inc, tamb)

    pdc0_per_geff = sdm(1000, 25) / 1000 * (2*2*13*6*20)

    poa_front_mod1_half1 = np.mean(poa_front[0:13, :], axis=0)
    poa_front_mod1_half2 = np.mean(poa_front[13:26, :], axis=0)
    poa_total_mod1_half1 = np.mean(poa_inc[0:13, :], axis=0)
    poa_total_mod1_half2 = np.mean(poa_inc[13:26, :], axis=0)
    poa_eff_mod1_half1 = np.mean(poa_eff[0:13, :], axis=0)
    poa_eff_mod1_half2 = np.mean(poa_eff[13:26, :], axis=0)
    tcell_mod1_half1 = pvlib.temperature.faiman(poa_total_mod1_half1, tamb)
    tcell_mod1_half2 = pvlib.temperature.faiman(poa_total_mod1_half2, tamb)
    
    if configuration == "2P":
        poa_front_mod2_half1 = np.mean(poa_front[26:39, :], axis=0)
        poa_front_mod2_half2 = np.mean(poa_front[39:52, :], axis=0)
        poa_total_mod2_half1 = np.mean(poa_inc[26:39, :], axis=0)
        poa_total_mod2_half2 = np.mean(poa_inc[39:52, :], axis=0)
        poa_eff_mod2_half1 = np.mean(poa_eff[26:39, :], axis=0)
        poa_eff_mod2_half2 = np.mean(poa_eff[39:52, :], axis=0)
        tcell_mod2_half1 = pvlib.temperature.faiman(poa_total_mod2_half1, tamb)
        tcell_mod2_half2 = pvlib.temperature.faiman(poa_total_mod2_half2, tamb)
    
    # GHI, no IAM, Tcell 25, linear PV
    pmp0 = pdc0_per_geff * ghi.values

    # Average POA monofacial by halves, no IAM, Tcell 25, linear PV
    pmp_mod1_half1 = 0.5 * pdc0_per_geff * poa_front_mod1_half1
    pmp_mod1_half2 = 0.5 * pdc0_per_geff * poa_front_mod1_half2
    pmp_mod1 = pmp_mod1_half1 + pmp_mod1_half2
    if configuration == "2P":
        pmp_mod2_half1 = 0.5 * pdc0_per_geff * poa_front_mod2_half1
        pmp_mod2_half2 = 0.5 * pdc0_per_geff * poa_front_mod2_half2
        pmp_mod2 = pmp_mod2_half1 + pmp_mod2_half2
        pmp1 = pmp_mod1 + pmp_mod2
    else:
        pmp1 = pmp_mod1

    # Average POA bifacial by halves, no IAM, Tcell 25, linear PV
    pmp_mod1_half1 = 0.5 * pdc0_per_geff * poa_total_mod1_half1
    pmp_mod1_half2 = 0.5 * pdc0_per_geff * poa_total_mod1_half2
    pmp_mod1 = pmp_mod1_half1 + pmp_mod1_half2
    if configuration == "2P":
        pmp_mod2_half1 = 0.5 * pdc0_per_geff * poa_total_mod2_half1
        pmp_mod2_half2 = 0.5 * pdc0_per_geff * poa_total_mod2_half2
        pmp_mod2 = pmp_mod2_half1 + pmp_mod2_half2
        pmp2 = pmp_mod1 + pmp_mod2
    else:
        pmp2 = pmp_mod1

    # Average POA bifacial by halves, with IAM, Tcell 25, linear PV
    pmp_mod1_half1 = 0.5 * pdc0_per_geff * poa_eff_mod1_half1
    pmp_mod1_half2 = 0.5 * pdc0_per_geff * poa_eff_mod1_half2
    pmp_mod1 = pmp_mod1_half1 + pmp_mod1_half2
    if configuration == "2P":
        pmp_mod2_half1 = 0.5 * pdc0_per_geff * poa_eff_mod2_half1
        pmp_mod2_half2 = 0.5 * pdc0_per_geff * poa_eff_mod2_half2
        pmp_mod2 = pmp_mod2_half1 + pmp_mod2_half2
        pmp3 = pmp_mod1 + pmp_mod2
    else:
        pmp3 = pmp_mod1

    # Average POA bifacial by halves, with IAM, Tcell by halves, linear PV
    gamma = (sdm(1000, 25.1) - sdm(1000, 24.9)) / 0.2 / sdm(1000, 25)

    pmp_mod1_half1 = 0.5 * pdc0_per_geff * poa_eff_mod1_half1 * (1 + gamma * (tcell_mod1_half1 - 25))
    pmp_mod1_half2 = 0.5 * pdc0_per_geff * poa_eff_mod1_half2 * (1 + gamma * (tcell_mod1_half2 - 25))
    pmp_mod1 = pmp_mod1_half1 + pmp_mod1_half2
    if configuration == "2P":
        pmp_mod2_half1 = 0.5 * pdc0_per_geff * poa_eff_mod2_half1 * (1 + gamma * (tcell_mod2_half1 - 25))
        pmp_mod2_half2 = 0.5 * pdc0_per_geff * poa_eff_mod2_half2 * (1 + gamma * (tcell_mod2_half2 - 25))
        pmp_mod2 = pmp_mod2_half1 + pmp_mod2_half2
        pmp4 = pmp_mod1 + pmp_mod2
    else:
        pmp4 = pmp_mod1

    # Average POA bifacial by halves, with IAM, Tcell by halves, nonlinear PV
    # cell-level SDM, but just add up the Pmp, no I-V curves.
    pmp_mod1_half1 = 0.5 * np.array([sdm(g, t) for g, t in zip(poa_eff_mod1_half1, tcell_mod1_half1)]) * (2*2*13*6*20)
    pmp_mod1_half2 = 0.5 * np.array([sdm(g, t) for g, t in zip(poa_eff_mod1_half2, tcell_mod1_half2)]) * (2*2*13*6*20)
    pmp_mod1 = pmp_mod1_half1 + pmp_mod1_half2
    if configuration == "2P":
        pmp_mod2_half1 = 0.5 * np.array([sdm(g, t) for g, t in zip(poa_eff_mod2_half1, tcell_mod2_half1)]) * (2*2*13*6*20)
        pmp_mod2_half2 = 0.5 * np.array([sdm(g, t) for g, t in zip(poa_eff_mod2_half2, tcell_mod2_half2)]) * (2*2*13*6*20)
        pmp_mod2 = pmp_mod2_half1 + pmp_mod2_half2
        pmp5 = pmp_mod1 + pmp_mod2
    else:
        pmp5 = pmp_mod1
    
    # cell-level POA bifacial, with IAM, Tcell by cell, cell-level SDM, mismatch
    # note: this is combining EMM with Geff and Tcell variation within module halves...
    pmp6 = get_row_iv(poa_eff, tcell, configuration)
    
    return pd.DataFrame({
        "poa_inc": np.mean(poa_inc, axis=0),
        "poa_eff": np.mean(poa_eff, axis=0),
        "rel front diffuse effect": pmp1 / pmp0 - 1,
        "abs front diffuse effect": pmp1 - pmp0,
        "rel back diffuse effect": pmp2 / pmp1 - 1,
        "abs back diffuse effect": pmp2 - pmp1,
        "rel iam effect": pmp3 / pmp2 - 1,
        "abs iam effect": pmp3 - pmp2,
        "rel tcell effect": pmp4 / pmp3 - 1,
        "abs tcell effect": pmp4 - pmp3,
        "rel nonlinearity effect": pmp5 / pmp4 - 1,
        "abs nonlinearity effect": pmp5 - pmp4,
        "rel mismatch effect": pmp6 / pmp5 - 1,
        "abs mismatch effect": pmp6 - pmp5,
        "pmp": pmp6,
    }, index=df.index)
