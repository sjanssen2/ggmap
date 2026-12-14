import os
import sys
import json
import shutil
from io import StringIO

import pandas as pd
from biom.table import Table
from skbio.tree import TreeNode

from ggmap import settings
from ggmap.execute import _executor, cluster_run


def sepp(counts, chunksize=10000, reference_database=settings.FILE_REFERENCE_SEPP,
         #reference_phylogeny=None, reference_alignment=None,
         #reference_taxonomy=None, #reference_info=None,
         alignment_subset_size=None, placement_subset_size=None,
         ppn=20, pmem='8GB', walltime='12:00:00', debug=False,
         environment=settings.QIIME2_ENV, **executor_args):
    """Tip insertion of deblur sequences into GreenGenes backbone tree.

    Parameters
    ----------
    counts : Pandas.DataFrame | Pandas.Series | biom.table.Table
        a) OTU counts in form of a Pandas.DataFrame.
        b) If providing a Pandas.Series, we expect the index to be a fasta
           headers and the colum the fasta sequences.
        c) a biom table
    reference_database : str
        Package holding reference phylogeny+alignment+taxonomy+info for SEPP.
        Should point by default to Greengenes 13.8 99% tree.
    alignment_subset_size : int
        Default: None, i.e. 1000
        Each placement subset is further broken into
        subsets of at most these many sequences and
        a separate HMM is trained on each subset.
        The default alignment subset size is set to
        balance the exhaustiveness of the alignment
        step with the running time.
    placement-subset-size : int
        Default: None, i.e. 5000
        The tree is divided into subsets such that
        each subset includes at most these many
        subsets. The placement step places the
        fragment on only one subset, determined
        based on alignment scores. The default
        placement subset is set to make sure the
        memory requirement of the pplacer step does
        not become prohibitively large.
    chunksize: int
        Default: 10000
        SEPP jobs seem to fail if too many sequences are submitted per job.
        Therefore, we can split your sequences in chunks of chunksize.
    debug : boolean
        Request --verbose and --p-debug from qiime2 plugin.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    ???"""
    def pre_execute(workdir, args):
        if (reference_database is None) or (reference_database == ""):
            raise ValueError("Reference database is not given!")
        if (not os.path.exists(reference_database)):
            raise ValueError("Reference database cannot be found at '%s'" % reference_database)
        chunks = range(0, len(seqs), args['chunksize'])
        for chunk, i in enumerate(chunks):
            # write all deblur sequences into one file per chunk
            chunkname = chunk + 1
            if (('use_grid' not in executor_args) or (executor_args['use_grid'] is True)) and \
               (settings.GRIDNAME == 'JLU') and \
               (len(chunks) == 1):
               chunkname = 'undefined'
            file_fragments = workdir + '/sequences%s.mfa' % chunkname
            f = open(file_fragments, 'w')
            chunk_seqs = seqs[i:i + args['chunksize']]
            for sequence in chunk_seqs:
                f.write('>%s\n%s\n' % (sequence, sequence))
            f.close()

    def commands(workdir, ppn, args):
        commands = []

        # import fasta sequences into qza
        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--output-path %s/rep-seqs${%s} '
             '--type "FeatureData[Sequence]"') %
            (workdir + ('/sequences${%s}.mfa' % settings.VARNAME_PBSARRAY), workdir, settings.VARNAME_PBSARRAY))

        ss_alignment = ""
        if args['alignment_subset_size'] is not None:
            ss_alignment = ' --p-alignment-subset-size %s ' % (
                args['alignment_subset_size'])
        ss_placement = ""
        if args['placement_subset_size'] is not None:
            ss_placement = ' --p-placement-subset-size %s ' % (
                args['placement_subset_size'])

        commands.append(
            ('qiime fragment-insertion sepp '
             '--i-representative-sequences %s/rep-seqs${%s}.qza '
             '--i-reference-database %s '
             '%s'
             '--p-threads %i '
             '%s%s'
             '--output-dir %s/res_${%s}') %
            (workdir, settings.VARNAME_PBSARRAY, reference_database,
             ' --p-debug --verbose ' if debug else '',
             ppn, ss_alignment, ss_placement, workdir,
             settings.VARNAME_PBSARRAY))

        # export the placements
        commands.append(
            ('qiime tools export '
             '--input-path %s/res_${%s}/placements.qza '
             '--output-path %s/res_${%s}/') %
            (workdir, settings.VARNAME_PBSARRAY, workdir, settings.VARNAME_PBSARRAY))

        # export the tree
        commands.append(
            ('qiime tools export '
             '--input-path %s/res_${%s}/tree.qza '
             '--output-path %s/res_${%s}/') %
            (workdir, settings.VARNAME_PBSARRAY, workdir, settings.VARNAME_PBSARRAY))

        if False:  # disabled with 2020.2 since we would need to have taxonomy archive available + RDP returns better results!
            # compute taxonomy from resulting tree and placements
            ref_taxonomy = ""
            if args['reference_taxonomy'] is not None:
                ref_taxonomy = \
                    " --i-reference-taxonomy %s " % args['reference_taxonomy']
                commands.append(
                    ('qiime fragment-insertion classify-otus-experimental '
                     '--i-representative-sequences %s/rep-seqs${%s}.qza '
                     '--i-tree %s/res_${%s}/tree.qza '
                     '--i-reference-taxonomy %s/taxonomy.qza '
                     '--o-classification %s/res_taxonomy_${%s}') %
                    (workdir, settings.VARNAME_PBSARRAY, workdir, settings.VARNAME_PBSARRAY, workdir, workdir, settings.VARNAME_PBSARRAY))

            # export taxonomy to tsv file
            commands.append(
                ('qiime tools export '
                 '--input-path %s/res_taxonomy_${%s}.qza '
                 '--output-path %s/res_taxonomy_${%s}/') %
                (workdir, settings.VARNAME_PBSARRAY, workdir, settings.VARNAME_PBSARRAY))

            # move taxonomy tsv to basedir
            commands.append(
                ('mv '
                 '%s/res_taxonomy_${%s}/taxonomy.tsv '
                 '%s/taxonomy_${%s}.tsv') %
                (workdir, settings.VARNAME_PBSARRAY, workdir, settings.VARNAME_PBSARRAY))

        return commands

    def post_execute(workdir, args):
        use_grid = executor_args['use_grid'] \
            if 'use_grid' in executor_args else True
        dry = executor_args['dry'] if 'dry' in executor_args else True

        files_placement = []
        for d in next(os.walk(workdir))[1]:
            if d.startswith('res_'):
                for f in next(os.walk(workdir+'/'+d))[2]:
                    if f == 'placements.json':
                        files_placement.append(workdir+'/'+d+'/'+f)
        # if we used several chunks, we need to merge placements to produce one
        # unified insertion tree in the end
        if len(files_placement) > 1:
            sys.stderr.write("step 1) merging placement files: ")
            static = None
            placements = []
            for file_placement in files_placement:
                f = open(file_placement, 'r')
                plcmnts = json.loads(f.read())
                f.close()
                placements.extend(plcmnts['placements'])
                if static is None:
                    del plcmnts['placements']
                    static = plcmnts
            with open('%s/all_placements.json' % (workdir), 'w') as outfile:
                static['placements'] = placements
                json.dump(static, outfile)
            sys.stderr.write(' done.\n')

            sys.stderr.write("step 2) placing fragments into tree: ...")
            # guppy ran for: and consumed 45 GB of memory for 2M, chunked 10k
            # sepp benchmark:
            # real	37m39.772s
            # user	31m3.906s
            # sys	3m49.602s
            cluster_run([
                ('$HOME/miniconda3/envs/%s/bin/guppy tog -o '
                 '%s/all_tree.nwk '
                 '%s/all_placements.json') % (environment,  workdir, workdir)],
                environment=environment,
                jobname='guppy_rename',
                result="%s/all_tree.nwk" % workdir,
                ppn=1, pmem='100GB', walltime='1:00:00',
                dry=dry,
                wait=True, use_grid=use_grid,
                timing=True, file_timing='%s/timing_guppy' % workdir,
                file_qid=workdir+'/slurm_process_id_guppy.txt')
            sys.stderr.write(' done.\n')
        else:
            sys.stderr.write("step 1+2) extracting newick tree and placements: ")
            shutil.copy('%s/res_1/tree.nwk' % workdir,
                        '%s/all_tree.nwk' % workdir)
            shutil.copy('%s/res_1/placements.json' % workdir,
                        '%s/all_placements.json' % workdir)
            sys.stderr.write(' done.\n')

        if False:
            sys.stderr.write("step 3) merge taxonomy: ")
            taxonomies = []
            for file_taxonomy in next(os.walk(workdir))[2]:
                if file_taxonomy.startswith('taxonomy_') and \
                   file_taxonomy.endswith('.tsv'):
                    taxonomies.append(pd.read_csv(workdir + '/' + file_taxonomy,
                                      sep="\t", index_col=0))
            if len(taxonomies) > 0:
                taxonomy = pd.concat(taxonomies)
            else:
                taxonomy = pd.DataFrame()
            sys.stderr.write(' done.\n')

        f = open("%s/all_tree.nwk" % workdir, 'r')
        tree = f.readlines()[0].strip()
        f.close()

        with open('%s/all_placements.json' % workdir) as json_file:
            plt_content = json.load(json_file)

        return {#'taxonomy': taxonomy,
                'tree': tree,
                'placements': plt_content['placements']}

    seqs = []
    if isinstance(counts, pd.DataFrame):
        seqs = sorted(counts.index)
    elif isinstance(counts, pd.Series):
        # typically, the input is an OTU table with index holding sequences.
        # However, if provided a Pandas.Series, we expect index are sequence
        # headers and single column holds sequences.
        asvs = counts.values
        seqs = pd.Series(index=asvs, data=asvs).sort_index()
    elif isinstance(counts, Table):
        seqs = pd.Series(index=counts.ids('observation'), data=counts.ids('observation')).sort_index()
    else:
        raise ValueError("unexpected data type for counts!")
    args = {'seqs': seqs,
            'reference_database': reference_database,
            #'reference_phylogeny': reference_phylogeny,
            #'reference_taxonomy': reference_taxonomy,
            #'reference_info': reference_info,
            'alignment_subset_size': alignment_subset_size,
            'placement_subset_size': placement_subset_size,
            'chunksize': chunksize}
    return _executor('sepp',
                     args,
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=ppn, pmem=pmem, walltime=walltime,
                     array=len(range(0, len(seqs), chunksize)),
                     environment=environment,
                     **executor_args)


def denovo_tree(counts, ppn=1, **executor_args):
    """Builds a de novo tree for given sequences using PyNAST + fasttree.

    Parameters
    ----------
    counts : Pandas.DataFrame | Pandas.Series
        a) OTU counts in form of a Pandas.DataFrame.
        b) If providing a Pandas.Series, we expect the index to be a fasta
           headers and the colum the fasta sequences.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    A newick string of the created phylogenetic tree."""
    def pre_execute(workdir, args):
        # store all unique sequences to a fasta file
        # as in sortmerna we need a header map, because fasttree will otherwise
        # throw strange errors
        file_fragments = workdir + '/sequences.mfa'
        file_mapping = workdir + '/headermap.tsv'
        f = open(file_fragments, 'w')
        m = open(file_mapping, 'w')
        for i, (header, sequence) in enumerate(args['seqs'].items()):
            f.write('>%s\n%s\n' % ('seq%i' % i, sequence))
            m.write('seq%i\t%s\n' % (i, header))
        f.close()
        m.close()

    def commands(workdir, ppn, args):
        commands = []

        commands.append('parallel_align_seqs_pynast.py -O %i -i %s -o %s' % (
            ppn,
            workdir+'/sequences.mfa',
            workdir))
        commands.append('fasttree -nt %s > %s' % (
            workdir+'/sequences_aligned.fasta',
            workdir+'/tree.newick'))

        return commands

    def post_execute(workdir, args):
        # load resulting tree
        f = open(workdir+'/tree.newick', 'r')
        tree = "".join(f.readlines())
        f.close()

        # parse header mapping file and rename sequence identifier
        hmap = pd.read_csv(workdir + '/headermap.tsv', sep='\t', header=None,
                           index_col=0)[1]
        return {'tree': tree,
                'hmap': hmap}

    def post_cache(cache_results):
        hmap = cache_results['results']['hmap']
        tree = TreeNode.read(StringIO(cache_results['results']['tree']), format='newick')
        for node in tree.tips():
            node.name = hmap.loc[node.name]

        cache_results['results']['tree'] = tree
        del cache_results['results']['hmap']
        return cache_results

    inp = sorted(counts.index)
    if type(counts) == pd.Series:
        # typically, the input is an OTU table with index holding sequences.
        # However, if provided a Pandas.Series, we expect index are sequence
        # headers and single column holds sequences.
        inp = counts.sort_index()

    seqs = inp
    if type(inp) != pd.Series:
        seqs = pd.Series(inp, index=inp).sort_index()

    return _executor('pynastfasttree',
                     {'seqs': seqs},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache=post_cache,
                     ppn=ppn,
                     **executor_args)


def denovo_tree_qiime2(counts, **executor_args):
    """Builds a de novo tree for given sequences using mafft + fasttree
       following the Qiime2 tutorial https://docs.qiime2.org/2017.9/tutorials
       /moving-pictures/#generate-a-tree-for-phylogenetic-diversity-analyses

    Parameters
    ----------
    counts : Pandas.DataFrame | Pandas.Series
        a) OTU counts in form of a Pandas.DataFrame.
        b) If providing a Pandas.Series, we expect the index to be a fasta
           headers and the colum the fasta sequences.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    {'tree': skbio.tree.TreeNode
        skbio TreeNode object.
    }
    """
    def pre_execute(workdir, args):
        # store all unique sequences to a fasta file
        # as in sortmerna we need a header map, because fasttree will otherwise
        # throw strange errors
        file_fragments = workdir + '/sequences.mfa'
        file_mapping = workdir + '/headermap.tsv'
        f = open(file_fragments, 'w')
        m = open(file_mapping, 'w')
        for i, (header, sequence) in enumerate(args['seqs'].items()):
            f.write('>%s\n%s\n' % ('seq%i' % i, sequence.upper()))
            m.write('seq%i\t%s\n' % (i, header))
        f.close()
        m.close()

    def commands(workdir, ppn, args):
        commands = []

        # import fasta sequences into qza
        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--output-path %s/rep-seqs '
             '--type "FeatureData[Sequence]"') %
            (workdir + '/sequences.mfa', workdir))
        # First, we perform a multiple sequence alignment of the sequences in
        # our FeatureData[Sequence] to create a FeatureData[AlignedSequence]
        # QIIME 2 artifact. Here we do this with the mafft program.
        commands.append(
            ('qiime alignment mafft '
             '--i-sequences %s/rep-seqs.qza '
             '--o-alignment %s/aligned-rep-seqs.qza '
             '--p-n-threads %i') %
            (workdir, workdir, ppn))
        # Next, we mask (or filter) the alignment to remove positions that are
        # highly variable. These positions are generally considered to add
        # noise to a resulting phylogenetic tree.
        commands.append(
            ('qiime alignment mask '
             '--i-alignment %s/aligned-rep-seqs.qza '
             '--o-masked-alignment %s/masked-aligned-rep-seqs.qza') %
            (workdir, workdir))
        # Next, we’ll apply FastTree to generate a phylogenetic tree from the
        # masked alignment.
        commands.append(
            ('qiime phylogeny fasttree '
             '--i-alignment %s/masked-aligned-rep-seqs.qza '
             '--o-tree %s/unrooted-tree.qza '
             '--p-n-threads %i') %
            (workdir, workdir, ppn))
        # The FastTree program creates an unrooted tree, so in the final step
        # in this section we apply midpoint rooting to place the root of the
        # tree at the midpoint of the longest tip-to-tip distance in the
        # unrooted tree.
        commands.append(
            ('qiime phylogeny midpoint-root '
             '--i-tree %s/unrooted-tree.qza '
             '--o-rooted-tree %s/rooted-tree.qza ') %
            (workdir, workdir))

        # export the phylogeny
        commands.append(
            ('qiime tools export '
             '--input-path %s/rooted-tree.qza '
             '--output-path %s') %
            (workdir, workdir))

        return commands

    def post_execute(workdir, args):
        # load resulting tree
        f = open(workdir+'/tree.nwk', 'r')
        tree = "".join(f.readlines())
        f.close()

        # parse header mapping file and rename sequence identifier
        hmap = pd.read_csv(workdir + '/headermap.tsv', sep='\t', header=None,
                           index_col=0)[1]
        return {'tree': tree,
                'hmap': hmap}

    def post_cache(cache_results):
        hmap = cache_results['results']['hmap']
        tree = TreeNode.read(StringIO(cache_results['results']['tree']), format='newick')
        for node in tree.tips():
            node.name = hmap.loc[node.name]

        cache_results['results']['tree'] = tree
        del cache_results['results']['hmap']
        return cache_results

    inp = sorted(counts.index)
    if type(counts) == pd.Series:
        # typically, the input is an OTU table with index holding sequences.
        # However, if provided a Pandas.Series, we expect index are sequence
        # headers and single column holds sequences.
        inp = counts.sort_index()

    seqs = inp
    if type(inp) != pd.Series:
        seqs = pd.Series(inp, index=inp).sort_index()

    return _executor('qiime2denovo',
                     {'seqs': seqs},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache=post_cache,
                     environment=settings.QIIME2_ENV,
                     **executor_args)
