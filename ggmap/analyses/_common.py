import sys
import pandas as pd
import matplotlib.pyplot as plt
from ggmap import settings


plt.switch_backend('Agg')
plt.rc('font', family='DejaVu Sans')
settings.init()


def writeReferenceTree(fp_reftree, workdir, fix_zero_len_branches=False,
                       verbose=sys.stderr, name_analysis='beta_diversity'):
    """Pre-process skbio tree to ensure every branch has a length info.

    Notes
    -----
    This is very costly and should only be done when really necessary!

    Paramaters
    ----------
    fp_reftree : str
        Filepath to reference phylogenetic tree for alpha- or beta- diversity
        computation.
    workdir : str
        Filepath to working directory of executore.
    fix_zero_len_branches : bool
        Default: False
        If True, add 0 length to branches without length information,
        otherwise just use the tree as is.
    """
    if fix_zero_len_branches:
        tree_ref = TreeNode.read(
            _get_ref_phylogeny(fp_reftree), format='newick')
        for node in tree_ref.preorder():
            if node.length is None:
                node.length = 0
        tree_ref.write(workdir+'/reference.tree')
    else:
        if verbose is not None:
            verbose.write(
                ('%s: skipping check for branches without '
                 'length information. Reactivate via fix_zero_le'
                 'n_branches=True.\n') % name_analysis)
        shutil.copyfile(
            _get_ref_phylogeny(fp_reftree),
            workdir+'/reference.tree')


def _get_ref_phylogeny(file_tree=None, env=settings.QIIME_ENV):
    """Use QIIME config to infer location of reference tree or pass given tree.

    Parameters
    ----------
    file_tree : str
        Default: None.
        If None is set, than we need to activate qiime environment, print
        config and search for the rigth path information.
        Otherwise, specified reference tree is returned without doing anything.
    env : str
        Default: global constant settings.QIIME_ENV value.
        Conda environment name for QIIME.

    Returns
    -------
    Filepath to reference tree.
    """
    if file_tree is not None:
        return file_tree
    if settings.FILE_REFERENCE_TREE is None:
        err = StringIO()
        with subprocess.Popen(("source activate %s && "
                               "print_qiime_config.py "
                               "| grep 'pick_otus_reference_seqs_fp:'" %
                               env),
                              shell=True,
                              stdout=subprocess.PIPE,
                              executable="bash") as call_x:
            out, err = call_x.communicate()
            if (call_x.wait() != 0):
                raise ValueError("_get_ref_phylogeny(): something went wrong")

            # convert from b'' to string
            out = out.decode()
            # split key:\tvalue
            out = out.split('\t')[1]
            # remove trailing \n
            out = out.rstrip()
            # chop '/rep_set/97_otus.fasta' from found path
            out = '/'.join(out.split('/')[:-2])
            settings.FILE_REFERENCE_TREE = out + '/trees/97_otus.tree'
    return settings.FILE_REFERENCE_TREE
