import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.interpolate import interp1d
from matplotlib.colors import TwoSlopeNorm
import time
from datetime import datetime
import os
from joblib import Parallel, delayed
from matplotlib.ticker import ScalarFormatter
formatter = ScalarFormatter(useMathText=True)
import astropy.constants as cst

from astropy.cosmology import Planck18  #for lambda_CDM
from astropy.cosmology import w0waCDM   #for CPL names

#-------------------------------------------------------
#---------------------- COSMOLOGY ----------------------
#-------------------------------------------------------

cosmology_LCDM = {"model":"LCDM", "H0":Planck18.H0.value, "Om0":Planck18.Om0} 
cosmology_CPL = {"model":"CPL", "H0":67.61, "Om0":0.3096, "w0":-0.838, "wa":-0.59} 

def comoving_distance(z, cosmo):
    """
    Comoving distance in Hz^-1.
    
    Parameters:
        z (float): redshift
        cosmo (dict): cosmology name containing name (str) and parameters (float)
        
    Returns:
        (float) comoving distance in Hz^-1 (or in s) """

    cosmology_name = cosmo["model"]

    if cosmology_name == "LCDM":
        d_c = Planck18.comoving_distance(z).value

    elif cosmology_name == "CPL":
        cosmo = w0waCDM(H0=cosmo["H0"],
                        Om0=cosmo["Om0"],
                        Ode0=1-cosmo["Om0"],
                        w0=cosmo["w0"], 
                        wa=cosmo["wa"])
        d_c = cosmo.comoving_distance(z).value

    return d_c*1.029e14 # Mpc into Hz^-1  

def luminosity_distance(z, cosmo):
    """
    Luminosity distance in Hz^-1.
    
    Parameters:
        z (float): redshift
        cosmo (dict): cosmology name containing name (str) and parameters (float)
        
    Returns:
        (float) luminosity distance in Hz^-1 (or in s) """


    cosmology_name = cosmo["model"]
    
    if cosmology_name == "LCDM":
        d_l = Planck18.luminosity_distance(z).value

    elif cosmology_name == "CPL":
        cosmo = w0waCDM(H0=cosmo["H0"],
                                Om0=cosmo["Om0"],
                                Ode0=1-cosmo["Om0"],
                                w0=cosmo["w0"], 
                                wa=cosmo["wa"])
        d_l = cosmo.luminosity_distance(z).value

    return d_l*1.029e14 # Mpc into Hz^-1  

def hubble_parameter(z, cosmo):
    """
    Hubble parameter in Hz.
    
    Parameters:
            z (float): redshift
            cosmo (dict): cosmology name containing name (str) and parameters (float)
            
    Returns:
            (float) Hubble parameter in Hz """
    
    cosmology_name = cosmo["model"]

    if cosmology_name == "LCDM":
        HH = Planck18.H(z).value

    elif cosmology_name == "CPL":
        cosmo = w0waCDM(H0=cosmo["H0"],
                        Om0=cosmo["Om0"],
                        Ode0=1-cosmo["Om0"],
                        w0=cosmo["w0"], 
                        wa=cosmo["wa"])
        HH = cosmo.H(z).value

    return HH*3.24078e-20  

#------------------------------------------------------------------------------------
#--------------------------------1. SAMPLE FUNCTIONS --------------------------------
#------------------------------------------------------------------------------------

#----------------------------- PROBABILITY DENSITIES -----------------------------

def rr(z):
    """
    BNS merger rate per unit of comoving volume per unit of time (Gpc^-3 yr^-1) 
    at the source's space-time location.

    Parameters:
        z (float): redshift

    Returns:
        (float) merger rate at redshift z in Gpc^-3 yr^-1
        """

    r = np.zeros(np.size(z))
    
    mask1 = (z>=0) & (z<=1)
    mask2 = (z>1) & (z<5)
    mask3 = z>=5
    r[mask1] = 1+2*z[mask1]
    r[mask2] = 3/4*(5-z[mask2])
    r[mask3] = 0

    return r

def P_z(z, cosmo):
    """
    Probability density function of the redshift distribution of GW sources (not normalised).
    
    Parameters:
        z (float): redshift
        cosmo (dict): cosmology name containing name (str) and parameters (float)
        
    Returns:
        (float): Probability density function at redshift z.
          """

    return 4 * np.pi * comoving_distance(z,cosmo)**2 * rr(z) / (hubble_parameter(z,cosmo) * (1 + z)) # 4*pi absent dans le code d'Ussan ?


def P_theta(theta):
    return np.sin(theta)

def P_i(i): 
    return np.sin(i)

#--------------------------------------- SAMPLING OF PARAMETERS ---------------------------------------

def sample_z(nb_of_events, cosmo, P=P_z, z_min=0, z_max=5, precision=10000):
    '''
    Draw random redshift values from the probability distribution function P_z.
    
    Parameters:
        nb_of_events (int): number of redshift value desired in the generated sample
        cosmo (dict): cosmology name containing name (str) and parameters (float)
        P (func): the probability distribution function to use. P_z by default.
        z_min (float): minimum redshift. 0 by default.
        z_max (float): maximum redshift. 5 by default.
        precision (int): number of points to use when approximating the PDF.
        
    Returns
        (np.array): array containing nb_of_events randomly sampled redshifts.
    '''

    z = np.linspace(z_min, z_max, precision) # grid of z for interpolation

    pdf = P(z,cosmo) # evaluate the pdf on the grid 
    pdf /= np.trapezoid(pdf, z) # normalize the pdf so that the total area under P(z) is equal to 1.

    cdf = np.cumsum(pdf) # construct the cumulative distribution function
    cdf /= cdf[-1] # normalize cdf so that its maximum is 1.

    u = np.random.uniform(0, 1, nb_of_events) # generate uniformly distributed random numbers between 0 and 1, 
                                              # they each represents a random cumulative probability.

    # convert the uniformly distributed probabilities into redshift values
    return np.interp(u, cdf, z)

def sample_t(nb_of_events_per_year,year):
    """
    Draw random coalescence time values 0 in seconds from a uniform distribution 
    between year-1 and year.
    Parameters:
        nb_of_events_per_year (int): number of events in one year.
    
    Returns
        (np.array): array containing nb_of_events_per_year randomly sampled time values. 
    """

    return np.random.uniform(31558149*(year-1), 31558149*year, nb_of_events_per_year) 
    # time in second (sideral years)

def sample_phi(nb_of_events):
    '''
    Draw random phi values (right ascencion) from a uniform distribution between 0 and 2*pi.
    
    Parameters:
        nb_of_events (int): number of phi value desired in the generated sample.
    
    Returns
        (np.array): array containing nb_of_events randomly sampled phi.    
    '''
    
    return np.random.uniform(0, 2*np.pi, nb_of_events)


def sample_theta(nb_of_events, P=P_theta, theta_min=0, theta_max=np.pi, precision=10000):
    '''
    Draw random theta values from the probability distribution function P_theta.
    
    Parameters:
        nb_of_events (int): number of theta value desired in the generated sample
        P (func): the probability distribution function to use. P_theta by default.
        theta_min (float): minimum theta. 0 by default.
        theta_max (float): maximum theta. pi by default.
        precision (int): number of points to use when approximating the PDF.
        
    Returns
        (np.array): array containing nb_of_events randomly sampled theta.
    '''   

    theta = np.linspace(theta_min, theta_max, precision) # grid of theta for interpolation

    pdf = P(theta) # evaluate the pdf on the grid 
    pdf /= np.trapezoid(pdf, theta) # normalize the pdf so that the total area under P(theta) is equal to 1.

    cdf = np.cumsum(pdf) # construct the cumulative distribution function
    cdf /= cdf[-1] # normalize cdf so that its maximum is 1.

    u = np.random.uniform(0, 1, nb_of_events) # generate uniformly distributed random numbers between 0 and 1, 
                                              # they each represents a random cumulative probability.

    # convert the uniformly distributed probabilities into redshift values
    return np.interp(u, cdf, theta)

def sample_psi(nb_of_events):
    '''
    Draw random psi (polarization angle) values from a uniform distribution between 0 and pi.
    
    Parameters:
        nb_of_events (int): number of psi value desired in the generated sample.
    
    Returns
        (np.array): array containing nb_of_events randomly sampled psi.    
    '''
    
    return np.random.uniform(0, np.pi, nb_of_events) # [0, 2*pi] in Ussan's code?


def sample_i(nb_of_events, P=P_i, i_min=0, i_max=np.pi/2, precision=10000):
    '''
    Draw random iota values from the probability distribution function P_iota.
    
    Parameters:
        nb_of_events (int): number of iota value desired in the generated sample
        P (func): the probability distribution function to use. P_theta by default.
        i_min (float): minimum theta. 0 by default.
        i_max (float): maximum theta. pi/2 by default.
        precision (int): number of points to use when approximating the PDF.
        
    Returns
        (np.array): array containing nb_of_events randomly sampled iota.
    '''   

    i = np.linspace(i_min, i_max, precision) # grid of i for interpolation

    pdf = P(i) # evaluate the pdf on the grid 
    pdf /= np.trapezoid(pdf, i) # normalize the pdf so that the total area under P(i) is equal to 1.

    cdf = np.cumsum(pdf) # construct the cumulative distribution function
    cdf /= cdf[-1] # normalize cdf so that its maximum is 1.

    u = np.random.uniform(0, 1, nb_of_events) # generate uniformly distributed random numbers between 0 and 1, 
                                              # they each represents a random cumulative probability.

    # convert the uniformly distributed probabilities into redshift values
    return np.interp(u, cdf, i)
    
def sample_the_masses(nb_of_events):
    """
    Samples the kind of event and the masses of the objects.

    Parameters:
        nb_of_events (int): number of psi value desired in the generated sample.

    Returns:
        m1 (np.array): array containing nb_of_events values of m1 in Hz^-1.
        m2 (np.array): array containing nb_of_events values of m2 in Hz^-1.
        BNS (np.array): True if BNS / False if BHNS.
        BHNS (np.array): True if BHNS / False if BNS.
    """

    # 3% chance of observing a BHNS
    
    u = np.random.uniform(0, 100, nb_of_events)
    
    BNS = u>=3 # True if this is a BNS / False this is a BHNS
    BHNS = u<3 # True if this is a BHNS / False if this is a BNS

    m_1 = np.zeros(nb_of_events)
    m_2 = np.zeros(nb_of_events)    

    # draw masses for BHNS
    m_1[BHNS] = np.random.uniform(1,2,len(u[BHNS])) # neutron star
    m_2[BHNS] = np.random.uniform(3,10,len(u[BHNS])) # Black hole

    # draw masses for BNS 
    m_1[BNS] = np.random.uniform(1,2,len(u[BNS]))
    m_2[BNS] = np.random.uniform(1,2,len(u[BNS])) # both neutron stars

    m_1 = m_1*4.9255e-6
    m_2 = m_2*4.9255e-6

    return m_1, m_2, BNS, BHNS

#--------------------------------------- ADDITIONAL PARAMETERS ---------------------------------------

def chirp_mass(z, m_1, m_2): 
    """Observed chirp mass in Hz^-1.
    
    Parameters:
        z (int): redshift
        m_1 (float): first mass in Hz^-1
        m_2 (float): second mass in Hz^-1
        
    Returns:
        (float): chirp mass in Hz^-1
    """

    return (1 + z)*(m_1 + m_2) * (m_1 * m_2 / (m_1+m_2)**2)**(3/5)

def frequency_LSO(z, m_1, m_2):
    """
    Frequency at the Last Stable Orbit (LSO), using the PN approximation.

    Parameters:
        z (float): Cosmological redshift of the source.
        m_1 (float): Mass of the first object, in natural/geometrized units (G = c = 1).
        m_2 (float): Mass of the second object, in natural/geometrized units (G = c = 1).

    Returns:
        (float): Observed LSO frequency, including the cosmological redshift factor.
    """

    # Total mass of the binary system
    M = m_1 + m_2

    # LSO frequency:
    #   f_LSO = 1 / [2*pi * (6M)^(3/2) * (1+z)]
    # The factor (1+z) accounts for cosmological redshift.
    # The frequency decreases with increasing total mass and redshift. 
    # The 6^3/2 factor comes from the LSO/ISCO radius r=6M of a non-spinning (Schwarzschild) black hole.
    return 1 / (6**(3/2) * 2*np.pi * (1 + z) * M)


#--------------------------------------- FINAL SAMPLING FUNCTION ---------------------------------------

def sample_the_events(nb_of_events, cosmo, year):
    """
    Sample the parameters of the "occured events" for a given observing year.

    Parameters:
        nb_of_events (int): expected number of events per year.
        cosmology (dict): cosmological model and parameters used to compute distances and H(z).
        year (int): observing year.

    Returns:
        events (dict): dictionary containing the sampled event properties:
            - "z": numpy.ndarray, 
                    redshift array, shape (nb_of_events,)
            - "d_l": numpy.ndarray, 
                    luminosity distance array, shape (nb_of_events,)
            - "theta": numpy.ndarray, 
                    theta array, shape (nb_of_events,)
            - "phi": numpy.ndarray, 
                    phi array, shape (nb_of_events,)
            - "psi": numpy.ndarray, 
                    polarization angle array, shape (nb_of_events,)
            - "i": numpy.ndarray, 
                    inclination angle array, shape (nb_of_events,)
            - "m_1": numpy.ndarray, 
                    mass 1 array, shape (nb_of_events,)
            - "m_2": numpy.ndarray, 
                    mass 2 array, shape (nb_of_events,)
            - "t": numpy.ndarray, 
                    observed coalescence time (t_c^o - t_initial) array, shape (nb_of_events,)
            - "BNS": numpy.ndarray, bol,
                    boolean array indicating if it is a BNS event, shape (nb_of_events,)
            - "BHNS": numpy.ndarray, bol,
                    array indicating if it is a BHNS event, shape (nb_of_events,)
            - "H(z)": numpy.ndarray, 
                    Hubble parameter array at each event redshift, shape (nb_of_events,)
            - "f_LSO": numpy.ndarray, 
                    last stable orbit frequency array, shape (nb_of_events,)
            - "Mc": numpy.ndarray, 
                    observed chirp mass array, shape (nb_of_events,)
            - "number of sampled events": int,
                    input nb_of_events
            - "cosmology": dict,
                    input cosmology dictionary
    """
    
    m_1, m_2, BNS, BHNS = sample_the_masses(nb_of_events)
    z = sample_z(nb_of_events,cosmo)

    events = {"z": z,
            "d_l": luminosity_distance(z,cosmo), 
            "theta": sample_theta(nb_of_events), 
            "phi": sample_phi(nb_of_events),
            "psi": sample_psi(nb_of_events), 
            "i": sample_i(nb_of_events), 
            "m_1": m_1,  
            "m_2": m_2,
            "t": sample_t(nb_of_events,year=year), 
            "BNS": BNS, 
            "BHNS": BHNS,
            "H": hubble_parameter(z,cosmo),
            "f_LSO": frequency_LSO(z,m_1,m_2),
            "Mc": chirp_mass(z,m_1,m_2),
            "number of sampled events": nb_of_events,
            "cosmology":cosmo}
    
    return events

#---------------------------------------------------------------------------------------------
#-------------------------------- 2. FILTER DETECTABLE EVENTS --------------------------------
#---------------------------------------------------------------------------------------------

#-------------------------------- FUNCTIONS INVOLVED IN SNR CALCULATION --------------------------------

def PSD_function(interferometer, step=10):
    """
    Construct an interpolating function for the one-sided Power Spectral Density (PSD) of an interferometer.

    Parameters:
        interferometer (dict): Dictionary containing the interferometer data. 
            It must contain an "ASD" entry, where ASD is a 2-column array:
                ASD[:, 0] = frequency [Hz]
                ASD[:, 1] = amplitude spectral density (ASD)
        step (int): Use every `step`-th point from the original ASD data when constructing the interpolation. 
            This reduces the number of points used for interpolation. The default is 10.

    Returns:
        PSD (function): A function that takes frequency (or an array of frequencies) as input and returns the interpolate PSD PSD(f).

    """

    # Extract the amplitude spectral density data from the interferometer dictionary.
    ASD = interferometer["ASD"]

    # Define the function PSD(f) that will be returned.
    def PSD(f):

        freq = ASD[::step, 0] # take freq value every steps (10 steps by default)
        Sh = ASD[::step, 1]**2 # PSD_function(f) = ASD(f)^2

        # Construct a cubic interpolator in log-log space.
        interp_log = interp1d(
            np.log(freq),
            np.log(Sh),
            kind='cubic',
            bounds_error=False
        )

        f = np.asarray(f)

        return np.exp(interp_log(np.log(f))) #     PSD(f) = exp[ interpolation(log(f)) ]

    # Return the interpolating function.
    return PSD  # Example:
                #     PSD = PSD_function(interferometer)
                #     noise = PSD(100)  # PSD at 100 Hz

def delta_t_star_function(f,Mc,blast=False):
    """
    Time before coalescence at a given frequency.

    Parameters:
        f (float): frequency in Hz
        Mc (float): chirp mass in Hz^-1
        blast (boolean): switch to disable the time offset.
            False (default): returns delta_t_star
            True: returns 0

    Returns: 
        delta_t_star = t*(f) - t_c^o, time before coalescence in s (it is negative)
    """

    O = 1

    if blast:
       # turn off time offset by returning 0
        O = 0
       
    return - 5/256 * (Mc)**(-5/3) * (np.pi*f)**(-8/3) * O 

def lower_frequency(t,Mc):
    """
    Frequency at a given time before coalescence.
    
    Parameters:
        t = t_c^o - t*(f), time before coalescence in s (positive)
        Mc (float): chirp mass in Hz^-1
    
    Returns: 
        f (float): lower frequency in Hz
    """
    return 1/np.pi * ( 256/5 * t * Mc**(5/3) )**(-3/8)

#-------------------------------- CHANGE OF BASIS MATRICES --------------------------------  

# for ET and CE (ground based telescopes)
    
def M_1_function(alpha,delta,psi):
    """
    Change of basis form th ebasis of the propagating GW into the basis of the celestial sphere frame.
    arXiv:gr-qc/9804014 eq. (6)

    Parameters:
        alpha (float): RA
        delta (float): DEC
        psi (float): polarization angle
    
    Returns:
        (np.array): change of basis matrix
    
    """

    M_1 = np.array([
        [np.sin(alpha)*np.cos(psi) - np.cos(alpha)*np.sin(delta)*np.sin(psi) , -np.cos(alpha)*np.cos(psi) - np.sin(alpha)*np.sin(delta)*np.sin(psi) , np.cos(delta)*np.sin(psi) ],
        
        [-np.sin(alpha)*np.sin(psi) - np.cos(alpha)*np.sin(delta)*np.cos(psi), np.cos(alpha)*np.sin(psi) - np.sin(alpha)*np.sin(delta)*np.cos(psi)  , np.cos(delta)*np.cos(psi) ],
        
        [               -np.cos(alpha)*np.cos(delta)                         ,             -np.sin(alpha)*np.cos(delta)                             ,        -np.sin(delta)     ]
        
    ])

    return M_1

def M_2_function(beta, lambda_, t):
    """
    Change of basis from the celestial sphere frame basis to the interferometer basis where the z-axis points 
    towards the zenith of the interferometer & the x-axis points South. 
    arXiv:gr-qc/9804014 eq. (7)

    Parameters:
        beta (float): latitude of the detector’s site
        lambda_ (float): longitude of the detector’s site
        t (float): sideral time (at t = 0, the longitude & the latitude of the interferometer are aligned 
            with the right ascension and the declination respectively.)
    
    Returns:
        (np.array): change of basis matrix
    """

    Omega_r = 2*np.pi/86164 # rotational angular velocity of the Earth

    angle = lambda_ + Omega_r*t

    if np.ndim(t) == 0:
        return np.array([
            [np.sin(beta)*np.cos(angle), np.sin(beta)*np.sin(angle), -np.cos(beta)],
            [-np.sin(angle)            ,       np.cos(angle)       ,      0       ],
            [np.cos(beta)*np.cos(angle), np.cos(beta)*np.sin(angle), np.sin(beta) ]
        ])

    M_2 = np.zeros((len(t), 3, 3))

    M_2[:, 0, 0] = np.sin(beta)*np.cos(angle)
    M_2[:, 0, 1] = np.sin(beta)*np.sin(angle)
    M_2[:, 0, 2] = -np.cos(beta)

    M_2[:, 1, 0] = -np.sin(angle)
    M_2[:, 1, 1] = np.cos(angle)
    M_2[:, 1, 2] = 0

    M_2[:, 2, 0] = np.cos(beta)*np.cos(angle)
    M_2[:, 2, 1] = np.cos(beta)*np.sin(angle)
    M_2[:, 2, 2] = np.sin(beta)

    return M_2

def M_3_function(chi,eta):
    """
    Change of basis from the celestial sphere frame basis to the interferometer basis where the z-axis points 
    towards the zenith of the interferometer & the x-axis points South. 
    arXiv:gr-qc/9804014 eq. (8)

    Parameters:
        chi (float): counter-clockwise angle from the East direction to the interferometer bisector
        eta (float): angle between the two arms of the interferometers
    
    Returns:
        (np.array): change of basis matrix
    """

    eta = - eta # this is an error of arXiv:gr-qc/9804014 that we correct here. 
                # With this minus sign, we get in deed eq. (12-13)

    M_3 = np.array([
        [-np.sin(chi + eta/2), np.cos(chi + eta/2) , 0 ],
        [-np.cos(chi + eta/2), -np.sin(chi + eta/2), 0 ],
        [          0         ,          0          , 1 ]
    ])

    return M_3

# additional matrices for DECIGO (space telescope)

def M_4_function(t, lambda_ecliptic):
    """
    Change of basis to take into account the orviatl motion of the telescope.

    Parameters:
        t (float): sideral time
        lambda (float): ecliptic longitude

    Returns:
        (np.array): change of basis matrix
    """

    omega = 2*np.pi/31558149 # angular frequency of the orbit motion
    angle = lambda_ecliptic + omega*t

    if np.ndim(t) == 0:
        return np.array([
            [ np.cos(angle), 0, np.sin(angle)],
            [ 0,             1, 0            ],
            [-np.sin(angle), 0, np.cos(angle)]
        ])

    M_4 = np.zeros((len(t), 3, 3))

    M_4[:, 0, 0] =  np.cos(angle)
    M_4[:, 0, 1] =  0
    M_4[:, 0, 2] =  np.sin(angle)

    M_4[:, 1, 0] =  0
    M_4[:, 1, 1] =  1
    M_4[:, 1, 2] =  0

    M_4[:, 2, 0] = -np.sin(angle)
    M_4[:, 2, 1] =  0
    M_4[:, 2, 2] =  np.cos(angle)

    return M_4

def M_5_function(zeta):
    """
    Change of basis to take into account the relative position of th edifferent interferometers.

    Parameters:
        zeta (float): counter-clockwise angle between the ecliptic orbit direction and 
            the first arm of the interferometer

    Returns:
        (np.array): change of basis matrix
    """

    M_5 = np.array([
        [np.cos(zeta)  , np.sin(zeta) , 0 ],
        [-np.sin(zeta) , np.cos(zeta) , 0 ],
        [         0    ,      0       , 1 ]
    ])

    return M_5

#-------------------------------- ANTENNA PATTERN FUNCTIONS --------------------------------  

def F_function_matrix(interferometer, blast=False):
    """
    Construct the gravitational-wave antenna pattern functions F_+(f,event)
    and F_x(f,event) for a given interferometer. They describe the detector's 
    response to the 2 GW polarization states (+ and x). 

    Parameters:
        interferometer (dict): Dictionary containing the interferometer parameters. The key
            interferometer["location"] must be either "earth" or "space".

    blast (bool, optional): switch to disable the time offset.
            False (default): returns frequency-dependent time correction delta_t_star(f) = t*(f) - t_c^o. 
                This makes the antenna patterns frequency dependent
            True: returns 0, the frequency-dependent time correction is removed.

    Returns:
        F_plus (function): Antenna pattern function for the + polarization.
            Called as F_plus(f, event).

        F_cross (function): Antenna pattern function for the x polarization.
            Called as F_cross(f, event).
    """

    # ================================================================
    # EARTH-BASED INTERFEROMETER
    # ================================================================
    if interferometer["location"] == "earth":

        # Earth's angular velocity in the celestial frame.
        omega = 2 * np.pi / 86164

        # Detector geographic latitude and longitude, converted to radians.
        b = interferometer["beta_°"] / 180 * np.pi
        l = interferometer["lambda_°"] / 180 * np.pi

        # Orientation of the interferometer bisector and angle between
        # the two arms, both converted from degrees to radians.
        c = interferometer["chi_°"] / 180 * np.pi
        e = interferometer["eta_°"] / 180 * np.pi

        # Unit vectors along the two interferometer arms in the detector frame.
        n_1 = np.array([1, 0, 0])
        n_2 = np.array([np.cos(e), np.sin(e), 0])

        # Matrix describing the orientation of the interferometer.
        M_3 = M_3_function(c, e)


        def F_plus(f, event):
            """
            Compute the antenna pattern F_+(f,event) for the + GW polarization.

            Parameters:
                f (float): frequency in Hz
                event (dict): dictionnary of the events from sample_the_events

            Returns:
                (function): F_+ function
            """

            # Frequency-dependent time offset associated with the GW frequency.
            delta_t_star = delta_t_star_function(
                f, event["Mc"], blast=blast
            )

            # Source parameters
            t = event["t"]
            theta = event["theta"]
            phi = event["phi"]
            psi = event["psi"]

            # Convert polar angle theta to declination delta.
            delta = np.pi / 2 - theta

            # In this convention, alpha is identified with phi.
            alpha = phi

            # Transform from the source/polarization frame.
            M_1_trans = M_1_function(alpha, delta, psi).T

            # Transform from the celestial frame to the detector frame,
            # including the detector's position and Earth's rotation.
            # The detector is evaluated at t + delta_t_star(f).
            M_2 = M_2_function(b, l, t + delta_t_star)

            # Total transformation from the source frame to the detector frame.
            M = M_3 @ M_2 @ M_1_trans
            M_trans = np.swapaxes(M, -1, -2)

            # Plus-polarization tensor in the source frame.
            H = np.array([
                [1,  0, 0],
                [0, -1, 0],
                [0,  0, 0]
            ])

            # Rotate the polarization tensor into the detector frame.
            H_tilda = M @ H @ M_trans

            # Project the transformed polarization tensor onto the two arms.
            # F_+ = 1/2 [ n1^T H_+ n1 - n2^T H_+ n2 ]
            return 1 / 2 * (
                np.einsum("i,tij,j->t", n_1, H_tilda, n_1)
                -
                np.einsum("i,tij,j->t", n_2, H_tilda, n_2)
            )


        def F_cross(f, event):
            """
            Compute the antenna pattern F_x(f,event) for the x GW polarization.

            Parameters:
                f (float): frequency in Hz
                event (dict): dictionnary of the events from sample_the_events

            Returns:
                (function): F_x function
            """
    

            # Frequency-dependent time offset associated with the GW frequency.
            delta_t_star = delta_t_star_function(
                f, event["Mc"], blast=blast
            )

            # Source parameters.
            t = event["t"]
            theta = event["theta"]
            phi = event["phi"]
            psi = event["psi"]

            # Convert polar angle theta to declination delta.
            delta = np.pi / 2 - theta

            alpha = phi

            # Transform from the source/polarization frame.
            M_1_trans = M_1_function(alpha, delta, psi).T

            # Account for detector position and Earth's rotation.
            M_2 = M_2_function(b, l, t + delta_t_star)

            # Total transformation into the detector frame.
            M = M_3 @ M_2 @ M_1_trans
            M_trans = np.swapaxes(M, -1, -2)

            # Cross-polarization tensor in the source frame.
            H = np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 0]
            ])

            # Rotate the polarization tensor into the detector frame.
            H_tilda = M @ H @ M_trans

            # Project onto the two interferometer arms:
            # F_x = 1/2 [ n1^T H_x n1 - n2^T H_x n2 ]
            return 1 / 2 * (
                np.einsum("i,tij,j->t", n_1, H_tilda, n_1)
                -
                np.einsum("i,tij,j->t", n_2, H_tilda, n_2)
            )


    # ================================================================
    # SPACE-BASED INTERFEROMETER
    # ================================================================
    elif interferometer["location"] == "space":

        # Angular velocity of the detector's heliocentric orbit.
        omega_year = 2 * np.pi / 31558149

        # Earth's obliquity (tilt of Earth's rotation axis relative
        # to the ecliptic plane), converted to radians.
        chi = 23.4 / 180 * np.pi

        # Detector arm opening angle.
        eta = interferometer["eta_°"] / 180 * np.pi

        # Initial ecliptic longitude of the detector.
        lambda_ecliptic = (
            interferometer["lambda_ecliptic_°"] / 180 * np.pi
        )

        # Orientation angle of the detector.
        zeta = interferometer["zeta_°"] / 180 * np.pi

        # Unit vectors along the two interferometer arms.
        n_1 = np.array([1, 0, 0])
        n_2 = np.array([np.cos(eta), np.sin(eta), 0])

        # Fixed transformations describing the space-based detector geometry.
        M_2 = M_2_function(0, 0, 0)
        M_3 = M_3_function(chi, 0)
        M_5 = M_5_function(zeta)


        def F_plus(f, event):
            """
            Compute the antenna pattern F_+(f,event) for the + GW polarization.

            Parameters:
                f (float): frequency in Hz
                event (dict): dictionnary of the events from sample_the_events

            Returns:
                (function): F_+ function
            """

            # Frequency-dependent time corresponding to GW frequency f.
            delta_t_star = delta_t_star_function(
                f, event["Mc"], blast=blast
            )

            # Source parameters.
            t = event["t"]
            theta = event["theta"]
            phi = event["phi"]
            psi = event["psi"]

            delta = np.pi / 2 - theta
            alpha = phi

            # Transform from the source/polarization frame.
            M_1_trans = M_1_function(alpha, delta, psi).T

            # Account for the orbital motion of the space-based detector.
            M_4 = M_4_function(
                t + delta_t_star,
                lambda_ecliptic
            )

            # Total transformation into the detector frame.
            M = M_5 @ M_4 @ M_3 @ M_2 @ M_1_trans
            M_trans = np.swapaxes(M, -1, -2)

            # Plus-polarization tensor.
            H = np.array([
                [1,  0, 0],
                [0, -1, 0],
                [0,  0, 0]
            ])

            # Rotate the polarization tensor into the detector frame.
            H_tilda = M @ H @ M_trans

            # Project onto the two detector arms.
            return 1 / 2 * (
                np.einsum("i,tij,j->t", n_1, H_tilda, n_1)
                -
                np.einsum("i,tij,j->t", n_2, H_tilda, n_2)
            )


        def F_cross(f, event):
            """
            Compute the antenna pattern F_x(f,event) for the x GW polarization.

            Parameters:
                f (float): frequency in Hz
                event (dict): dictionnary of the events from sample_the_events

            Returns:
                (function): F_x function
            """

            # Frequency-dependent time corresponding to GW frequency f.
            delta_t_star = delta_t_star_function(
                f, event["Mc"], blast=blast
            )

            # Source parameters.
            t = event["t"]
            theta = event["theta"]
            phi = event["phi"]
            psi = event["psi"]

            delta = np.pi / 2 - theta
            alpha = phi

            # Transform from the source/polarization frame.
            M_1_trans = M_1_function(alpha, delta, psi).T

            # Account for the orbital motion of the space-based detector.
            M_4 = M_4_function(
                t + delta_t_star,
                lambda_ecliptic
            )

            # Total transformation into the detector frame.
            M = M_5 @ M_4 @ M_3 @ M_2 @ M_1_trans
            M_trans = np.swapaxes(M, -1, -2)

            # Cross-polarization tensor.
            H = np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 0]
            ])

            # Rotate the polarization tensor into the detector frame.
            H_tilda = M @ H @ M_trans

            # Project onto the two detector arms.
            return 1 / 2 * (
                np.einsum("i,tij,j->t", n_1, H_tilda, n_1)
                -
                np.einsum("i,tij,j->t", n_2, H_tilda, n_2)
            )


    # Return the two antenna pattern functions.
    return F_plus, F_cross

#-------------------------------- SNR FUNCTION --------------------------------  

def rho_network_function(events, F, PSD_function, f_min, f_max, network):
    """
    Compute the total network signal-to-noise ratio (SNR) for a set of GW events.

    Parameters:
        events (dict): Dictionary containing the parameters of the GW events.
            Required keys are:
                "t" : array-like
                    Time before coalescence / reference time of each event.
                "i" : array-like
                    Inclination angle of each event, in radians.
                "f_LSO" : array-like
                    Last stable orbit (LSO) frequency of each event, in Hz.
                "theta" : array-like
                    Polar angle of the source sky position, in radians.
                "phi" : array-like
                    Azimuthal angle of the source sky position, in radians.
                "psi" : array-like
                    GW polarization angle, in radians.
                "Mc" : array-like
                    Chirp mass of each event.
                "d_l" : array-like
                    Luminosity distance of each event.
                "z" : array-like
                    Redshift of each event. Its length is used to determine
                    the number of events.

        F (list or np.array): Collection of antenna pattern functions.
            The first `len(network)` elements correspond to F_+ for each
            interferometer, while the next `len(network)` elements correspond
            to F_x.
            For interferometer i:
                F[i]     -> F_+
                F[i+n]   -> F_x
            where n = len(network).
            Each antenna pattern function must have the form:
                F_plus(f, event)
                F_cross(f, event)
            and return the detector response evaluated at frequency `f`.

        PSD_function (list or np.array of callable): One-sided noise power spectral density (PSD) for each interferometer.
            `PSD_function[i]` must be a callable function of frequency:
                PSD_function[i](f)
            returning the noise PSD at frequency `f`.

        f_min (np.array): Minimum frequency of the analysis for each interferometer, in Hz.
            `f_min[i]` is the lower frequency cutoff for interferometer i.

        f_max (np.array): Maximum frequency of the analysis for each interferometer, in Hz.
            `f_max[i]` is the upper frequency cutoff for interferometer i.

        network (list): List of interferometers forming the detector network.
            Each element describes one interferometer. Only the length of
            `network` is used directly in this function to determine the
            number of detectors.

    Returns:
        rho (np.array): Network signal-to-noise ratio for each GW event.
            The result has one value per event. 
            Events that do not satisfy the inclination-angle selection or
            whose frequency integration range is invalid are assigned rho = 0.
    """

    number = int(len(network)) # total number of interferometers

    def integral(PSD_function_,f_min_,f_max_,F_plus,F_cross):

        def integrand(f,j):

            event = {"t":events["t"][j],
                     "i":events["i"][j], 
                     "f_LSO":events["f_LSO"][j],
                     "theta":events["theta"][j],
                     "phi":events["phi"][j],
                     "psi":events["psi"][j],
                     "Mc":events["Mc"][j],
                     "d_l":events["d_l"][j]}

                                                                                                                                                                                     
            return 4 / PSD_function_(f) * f**(-7/3) * (1/event["d_l"])**2 * (5*np.pi/96)*np.pi**(-7/3)*event["Mc"]**(5/3)* ( F_plus(f,event)**2*(1+np.cos(event["i"])**2)**2 + F_cross(f,event)**2*4*np.cos(event["i"])**2 )
        integral = []

        for j in range(len(events["z"])):
    
            if events["i"][j] > ( 20/180 * np.pi):  # only considering events with electromagnetic counterpart (iota > 20°) 
                integral.append(0)

            else:
                fmin = np.maximum(f_min_, lower_frequency(events["t"][j],events["Mc"][j]))
                fmax = np.minimum(f_max_, 2*events["f_LSO"][j])

                if fmin>fmax:
                    integral.append(0)

                else:
                    f_grid = np.logspace(np.log10(fmin), np.log10(fmax), 100)
                    y = integrand(f_grid,j)
                    integral.append(np.trapezoid(y, f_grid))
        
        integral = np.array(integral)
        return integral
    
    list_rho_sqr = []

    for i,interferometer in enumerate(network):

        # start = time.time()

        list_rho_sqr.append(np.absolute(integral(PSD_function[i], f_min[i], f_max[i], F[i], F[i+number])))

        # end = time.time()
        # print(interferometer["name"]+f" Execution time: {end - start:.4f} seconds")

    rho =  np.sqrt( np.sum(np.array(list_rho_sqr), axis=0))  
    #rho = np.sqrt( np.sum(np.array([ np.absolute(integral(PSD_function[i],f_min[i],f_max[i],F[i],F[i+n])) for i in range(n)]),axis=0))
    
    return rho

#---------------------------------------------------------------------------------------------
#------------------------------------ 3. ESTIMATE ERRORS -------------------------------------
#---------------------------------------------------------------------------------------------

#-------------------------------- INSTRUMENTAL ERROR --------------------------------  

def sigma_inst(d_l,rho): 
    """
    Instrumental error on the luminosity distance.
    
    Parameters:
        d_l (np.array, float): luminosity distance in Mpc
        rho (np.array, float): SNR
        
    Returns:
        (np.array, float): instrumental error on the luminosity distance
    """

    if d_l.size == 0 or rho.size == 0:
        return np.array([])
    
    return d_l/rho

#-------------------------------- WEAK LENSING ERROR --------------------------------  

def sigma_lens(z,d_l):  
    """
    Weak lensing error on the luminosity distance.
    
    Parameters:
        z (np.array, float): redshift
        d_l (np.array, float): luminosity distance in Mpc
        
    Returns:
        (np.array, float): weak lensing error on the luminosity distance
    """

    return d_l * 0.066*  ((1-( 1+z)**(-1/4) )*4)**1.8 * (1 - 0.3/(np.pi/2) *  np.arctan(z/0.073))

#-------------------------------- PECULIAR VELOCITY ERROR --------------------------------  

def sigma_pv(z,d_l,H,vv=300):
    """
    Peculiar velocity error on the luminosity distance.
    
    Parameters:
        z (np.array, float): redshift
        d_l (np.array, float): luminosity distance in Mpc
        H (np.array, float): Hubble parameter in km/(s.Mpc)
        vv (float, optional): velocity dispersion in km/s. Default 300 km/s.
        
    Returns:
        (np.array, float): peculiar velocity error on the luminosity distance
    """

    c = float( np.array( cst.c.to('km/s') ) )     

    return d_l * (1 + (1+z)**2 / (H*d_l)) * vv/c 

#---------------------------------------------------------------------------------------------
#--------------------------- 4. EFFECTS OF GLOBAL MATTER VELOCITY ----------------------------
#---------------------------------------------------------------------------------------------

def mock_catalog_network(events, dipole, network):
    """Create a mock gravitational-wave catalogue for a given detector network.

    The function selects the GW events that are detectable by the specified
    detector network, adds instrumental, lensing, and peculiar-velocity noise
    to their luminosity distances, and introduces a dipole-induced perturbation
    to the observed redshift. It then computes the luminosity distance
    corresponding to the dipole-shifted redshift and stores both the true and
    observed quantities in a new catalogue.

    Parameters:
        events (dict): Dictionary containing the parameters of the GW events (return of function sample_the_events).
            Required keys are:
            "t" : array-like
                Time before coalescence / reference time of each event.
            "i" : array-like
                Inclination angle of each event, in radians.
            "f_LSO" : array-like
                Last stable orbit (LSO) frequency of each event, in Hz.
            "theta" : array-like
                Polar angle of the source sky position, in radians.
            "phi" : array-like
                Azimuthal angle of the source sky position, in radians.
            "psi" : array-like
                GW polarization angle, in radians.
            "Mc" : array-like
                Chirp mass of each event.
            "d_l" : array-like
                True luminosity distance of each event.
            "z" : array-like
                True cosmological redshift of each event. Its length determines
                the total number of simulated events.
            "H(z)" : array-like
                Hubble parameter evaluated at the redshift of each event. Used
                to compute the peculiar-velocity contribution to the luminosity
                distance uncertainty.
            "cosmology" : dict
                Cosmological model used to compute luminosity distances. The
                dictionary must contain the information required by
                ``luminosity_distance`` and a ``"model"`` entry describing the
                cosmological model.
            "number of sampled events" : int
                Total number of events initially sampled.
        dipole (dict): Dictionary describing the observer/matter velocity dipole. Required keys are:
            "v" : float
                Magnitude of the dipole velocity in km/s.
            "theta_d" : float
                Polar angle of the dipole direction, in radians.
            "phi_d" : float
                Azimuthal angle of the dipole direction, in radians.

        network (dict): Dictionary describing the detector network. Required keys are
            "network" : list
                List of detector/interferometer dictionaries. Each interferometer
                must contain the parameters required by ``PSD_function`` and
                ``F_function_matrix``, including ``"location"``, ``"f_min"``,
                and ``"f_max"``. For space-based detectors, the noise spectral
                density is taken directly from the ``"PSD"`` entry.
            "name" : str
                Name of the detector network.

    Returns:
        mock_data (dict): Dictionary containing the parameters of the detected events together
            with their simulated observational quantities. In addition to the original event parameters, 
            the following keys are added:
            "z_observed" : array-like
                Redshift including the dipole-induced perturbation,
                z_observed = z + (1 + z) * (v · r) / c,
                where ``v · r`` is the projection of the dipole velocity along the
                source direction.
            "d_l_truth_if_z0" : array-like
                True luminosity distance of the event before observational noise
                is added.
            "d_l_observed" : array-like
                Simulated observed luminosity distance, including instrumental,
                lensing, and peculiar-velocity noise.
            "d_l_truth_if_z_observed" : array-like
                Luminosity distance calculated from the dipole-shifted redshift
                ``z_observed`` using the specified cosmology.
            "sigma" : array-like
                Total luminosity-distance uncertainty, obtained by combining the
                instrumental, lensing, and peculiar-velocity uncertainties in
                quadrature.
            "sigma_inst" : array-like
                Instrumental contribution to the luminosity-distance uncertainty.
            "sigma_lens" : array-like
                Weak-lensing contribution to the luminosity-distance uncertainty.
            "number of observed events" : int
                Number of events satisfying the network detection criterion
                ``rho_network > 8``.
            "v" : float
                Dipole velocity amplitude in km/s.
            "l" : float
                Dipole direction expressed as Galactic longitude in degrees.
            "b" : float
                Dipole direction expressed as Galactic latitude in degrees.
            "model" : str
                Name of the cosmological model.
            "rho_of_all_events" : array-like
                Network signal-to-noise ratio (SNR) for all simulated events.
            "rho" : array-like
                Network SNR of the detected events only.
            "telescope" : str
                Name of the detector network.
            "cosmology" : dict
                Cosmology dictionary supplied in ``events``.

    Notes:
    An event is considered observed if its network signal-to-noise ratio
    satisfies

        rho_network > 8.

    The luminosity-distance uncertainty is modeled as

        sigma = sqrt(sigma_inst^2 + sigma_lens^2 + sigma_pv^2),

    where the instrumental, weak-lensing, and peculiar-velocity contributions
    are assumed to be independent.

    The observed luminosity distance is generated as a Gaussian perturbation
    around the true luminosity distance:

        d_l_observed = d_l_truth + Normal(0, sigma).

    The dipole modifies the observed redshift according to the projection of
    the velocity vector onto the source direction. The speed of light is
    taken to be ``c = 3e5 km/s``.

    The function uses NumPy's global random-number generator when generating
    the luminosity-distance noise, so repeated calls will generally produce
    different mock catalogues unless the NumPy random seed is controlled
    externally.
    """


    #start = time.time()
    #current_time = datetime.now().strftime("%H:%M:%S")
    #print("Launched at:", current_time)
    
    F, PSD, f_min, f_max = [], [], [], []

    for interferometer in network["network"]:

        if interferometer["location"]=="space":
            PSD.append(interferometer["PSD"])

        else:
            PSD.append(PSD_function(interferometer))

        f_min.append(interferometer["f_min"])
        f_max.append(interferometer["f_max"])

    for k in range(2):
        for interferometer in network["network"]:
            F.append(F_function_matrix(interferometer)[k])
                                                
    ######################## SELECTING THE OBSERVED EVENTS ##########################
    
    rho_network = rho_network_function(events,F,PSD,f_min,f_max,network["network"])
    mask_observed = rho_network>8
    n = np.size(mask_observed[mask_observed]) #number of observed data
    mock_data = {parameters: values[mask_observed] for parameters, values in events.items() if (parameters!="number of sampled events")and(parameters!="cosmology")} 
    mock_data["cosmology"] = events["cosmology"]
    mock_data["number of sampled events"] = events["number of sampled events"]
    
    ######################## ADDING THE NOISE inst & lens on d_l ##############################
    
    d_l_truth = mock_data['d_l']
    sigma_inst_ = sigma_inst(d_l_truth,rho_network[mask_observed])
    sigma_lens_ = sigma_lens(mock_data["z"],mock_data["d_l"])
    sigma_pv_ = sigma_pv(mock_data["z"],mock_data["d_l"],mock_data["H"])                                                   #sigma pv is small compared to sigma lens
    sigma = np.sqrt( sigma_inst_**2 + sigma_lens_**2 + sigma_pv_**2 ) 
    d_l_observed = d_l_truth + np.random.normal(loc=np.zeros(n), scale=sigma)
    #rng = np.random.default_rng(42)
    #d_l_observed = d_l_truth + rng.normal(loc=np.zeros(n), scale=sigma)
    
    ############ adding the dipole effect on the observed z #####################
    
    v = dipole["v"] # matter velocity in km/s
    c = float( np.array( cst.c.to('km/s') ) )  
    theta_d = dipole["theta_d"]
    phi_d = dipole["phi_d"]
    
    #position r of the source in the sky
    theta = mock_data["theta"] 
    phi = mock_data["phi"]
    
    v_dot_r = v*(np.sin(theta_d)*np.cos(phi_d)*np.sin(theta)*np.cos(phi) 
            + np.sin(theta_d)*np.sin(phi_d)*np.sin(theta)*np.sin(phi)
            + np.cos(theta_d)*np.cos(theta) )
    
    z = mock_data["z"]
    z_observed = z + (1+z)*v_dot_r/c
    
    ##################### d_L(z) computing using the shifted z due to the dipole ####################
    cosmology = events["cosmology"]
    d_l_truth_if_z_observed = luminosity_distance(z_observed,cosmology)
    
    ####################### UPDATING THE DICTIONNARY mock_data ##########################
    
    mock_data["z_observed"] = z_observed
    mock_data["d_l_truth_if_z0"] = d_l_truth
    mock_data["d_l_observed"] = d_l_observed
    mock_data["d_l_truth_if_z_observed"] = d_l_truth_if_z_observed
    mock_data["sigma"] = sigma
    mock_data["sigma_inst"] = sigma_inst_
    mock_data["sigma_lens"] = sigma_lens_
    #mock_data["sigma_pv"] = sigma_pv_
    mock_data["number of observed events"] = n
    mock_data["v"] = dipole["v"]
    mock_data["l"] = (dipole["phi_d"] - np.pi)/np.pi*180
    mock_data["b"] = (np.pi/2 - dipole["theta_d"])/np.pi*180
    mock_data["model"] = cosmology["model"]
    mock_data["rho_of_all_events"] = rho_network
    mock_data["rho"] = rho_network[mask_observed]
    mock_data["telescope"] = network["name"]
    mock_data["cosmology"] = cosmology
    #start = time.time()
    #end = time.time()
    #print(f"Total execution time: {end - start:.4f} seconds")
    return mock_data
#####################################################################################
# #####################################


