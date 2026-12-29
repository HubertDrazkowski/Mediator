"""Public identifiers, labels and data conventions for all figures."""
TAUS=('0.0001','0.1')
FAMILY=['smooth_'+t for t in TAUS]+['frv_'+t for t in TAUS]
FOCUS=['CTsallis-Action','CTsallis-Context']+FAMILY
GUIDE='frv_0.0001'
LABELS={
    'Tsallis-INF':'Tsallis-INF','CTsallis-Action':'CTsallis-Action','CTsallis-Context':'CTsallis-Mediator',
    **{a:'CTsallis-INF' for a in FAMILY},'Ito':'SPM','EXP4MF':'EXP','EXP4MF-RV':'EXP-RV',
    'PECUCB':'PE','CUCB':'CUCB','CTS':'CTS','CUCB2':'CUCB2'}
COLORS={'Tsallis-INF':'#737C8D','CTsallis-Action':'#2369AC','CTsallis-Context':'#088066',
        'smooth_0.0001':'#7547B9','smooth_0.1':'#DA542B','frv_0.0001':'#7547B9','frv_0.1':'#DA542B',
        'Ito':'#2F4D6B','EXP4MF':'#AE6A03','EXP4MF-RV':'#9C6698','PECUCB':'#D29D29',
        'CUCB':'#845432','CTS':'#008EAD','CUCB2':'#697D28'}
DIMS=[(80,30),(30,80),(60,60)]
MODES=['stationary','baseline_switching','random_baseline_piecewise']
FITS=['true','online_500','online_2000']
def tag(i,j,k=None):
    a,z=DIMS[i]
    if k is None:return f'e1_{a}_{z}_{MODES[j]}_true'
    return f'online_{a}_{z}_{MODES[j]}_{FITS[k]}'
def order(panel):
    return [a for a in LABELS if a!='EXP4MF-RV' or panel.startswith('online_')]

def na(panel, method):
    return (method == 'CUCB2' and panel.startswith(('random_', 'transpose_'))
            and ('__fit' not in panel or panel.endswith('__fit0')))


def ratio(side, n):
    return 2*(n-1)/(n-2)**2 if side == 'vertex' else (n+5)/2
def estimator(a):return ('FRV' if a.startswith('frv_') else 'RV') if a in FAMILY else ''
def tau(a):return a.split('_')[-1] if a in FAMILY else ''
