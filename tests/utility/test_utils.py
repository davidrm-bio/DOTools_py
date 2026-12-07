import numpy as np

from dotools_py._custom_class import InputError
import dotools_py as do

def test_utils():
    import dotools_py._utils as utils
    from dotools_py.logger import set_verbosity

    adata = do.dt.example_10x_processed()

    # Test iterase_input
    assert  isinstance(utils.iterase_input(8.), list)
    assert  isinstance(utils.iterase_input(int(8)), list)
    try:
        _ = utils.iterase_input(bool)
    except InputError:
        pass

    # Test check_missing
    try:
        utils.check_missing(adata, features="ACTA2")
    except AssertionError:
        pass

    # Test get_path_utils
    #try:
    #    utils.check_r_package("fake")
    #except ModuleNotFoundError:
    #    pass
    #except Exception: # rpy2 might not work in github
    #    pass

    # Test logsem
    tmp = adata.to_df()
    sem = utils.logsem(tmp.iloc[:,0].to_numpy())
    assert isinstance(sem, np.float32)

    # Test x_is_raw_count
    try:
        utils.x_is_raw_counts(adata, inverse=False)
    except ValueError:
        pass

    # Test logger verbosity
    try:
        set_verbosity(5)
    except ValueError:
        pass

