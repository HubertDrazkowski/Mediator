"""Publication display names and aliases for earlier configuration files."""
DISPLAY_NAMES = {
    'Tsallis-INF': 'Tsallis-INF', 'CTsallis-Action': 'CTsallis-Action',
    'CTsallis-Context': 'CTsallis-Mediator',
    'smooth_0.0001': 'CTsallis-INF RV τ=0.0001', 'smooth_0.1': 'CTsallis-INF RV τ=0.1',
    'frv_0.0001': 'CTsallis-INF FRV τ=0.0001', 'frv_0.1': 'CTsallis-INF FRV τ=0.1',
    'Ito': 'SPM', 'EXP4MF': 'EXP', 'EXP4MF-RV': 'EXP-RV',
    'PECUCB': 'PE', 'CUCB': 'CUCB', 'CTS': 'CTS', 'CUCB2': 'CUCB2',
}

ALIASES = {v:k for k,v in DISPLAY_NAMES.items()}
ALIASES.update({'CTsallis-INF': 'frv_0.0001',
                'EXP4MF (IW)': 'EXP4MF', 'EXP4MF (RW)': 'EXP4MF-RV'})
