import os
import sys
import shutil

import pandas as pd

from ggmap import settings
from ggmap.execute import _executor, _md5
from ggmap.snippets import sync_counts_metadata, pandas2biom


def taxonomy_RDP(counts, fp_classifier, ppn=4, environment=settings.QIIME2_ENV, **executor_args):
    """Uses q2-feature-classifier to obtain taxonomic lineages for features
       in counts table.

    Paramaters
    ----------
    counts : Pandas.DataFrame
        OTU counts
    fp_classifier : str
        Filepath to Qiime2 pre-trained sklearn based classifier.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    Pandas.DataFrame with lineage strings and confidence for each feature."""

    def pre_execute(workdir, args):
        # store counts as a biom file
        with open(workdir+'/features.fasta', 'w') as f:
            for feature in args['features']:
                f.write('>%s\n%s\n' % (feature, feature))

    def commands(workdir, ppn, args):
        commands = []

        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--type "FeatureData[Sequence]" '
             # '--source-format BIOMV210Format '
             '--output-path %s ') %
            (workdir+'/features.fasta', workdir+'/input.qza'))
        commands.append(
            ('qiime feature-classifier classify-sklearn '
             '--i-reads %s '
             '--i-classifier %s '
             '--o-classification %s '
             '--p-n-jobs %i') %
            (workdir+'/input.qza',
             args['fp_classifier'],
             workdir+'/taxonomyRDP.qza',
             ppn))
        commands.append(
            ('qiime tools export '
             '--input-path %s/taxonomyRDP.qza '
             '--output-path %s') %
            (workdir, workdir))
        return commands

    def post_execute(workdir, args):
        taxonomy = pd.read_csv('%s/taxonomy.tsv' % workdir, sep="\t",
                               index_col=0)
        return taxonomy

    return _executor('taxRDP',
                     {'features': sorted(list(counts.index)),
                      'fp_classifier': fp_classifier},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=environment,
                     ppn=ppn,
                     **executor_args)

def taxonomy(metadata : pd.DataFrame, counts : pd.DataFrame, taxonomy : pd.Series,
             fp_results, infix="", ppn=1, **executor_args):
    """"""

    # general sanity checks
    (counts, metadata) = sync_counts_metadata(counts, metadata)
    def pre_execute(workdir, args):
        # store counts as a biom file
        pandas2biom(workdir+'/input.biom', args['counts'])

        # write metadata to tmp file
        args['metadata'].to_csv(
            workdir+'/metadata.tsv', sep="\t", index_label='sample_name')

        # store taxonomy
        if (len(set(args['counts'].index) - set(args['taxonomy'].index)) > 0):
            raise ValueError("Not all features in your count table are covered by your taxonomy!")
        args['taxonomy'].name = 'Taxon'
        args['taxonomy'].loc[set(args['counts'].index) & set(args['taxonomy'].index)].to_frame().to_csv(
            workdir+'/taxonomy.tsv', sep="\t", index_label='Feature ID')

    def commands(workdir, ppn, args):
        commands = []

        commands.append((
            'qiime tools import '
            '--input-path %s/input.biom '
            '--output-path %s/counts '
            '--type "FeatureTable[Frequency]"') % (workdir, workdir))
        commands.append((
            'qiime tools import '
            '--input-path %s/taxonomy.tsv '
            '--output-path %s/taxonomy.qza '
            '--type "FeatureData[Taxonomy]"') % (workdir, workdir))
        commands.append((
            'qiime taxa barplot '
            '--i-table %s/counts.qza '
            '--i-taxonomy %s/taxonomy.qza '
            '--m-metadata-file %s/metadata.tsv '
            '--o-visualization %s/taxa_barplot.qzv ') % (
            workdir, workdir, workdir, workdir))

        return commands

    def post_execute(workdir, args):
        os.makedirs(fp_results, exist_ok=True)
        fp = os.path.join(fp_results, 'taxa_barplot%s.qzv' % infix)
        shutil.move("%s/taxa_barplot.qzv" % workdir, fp)
        sys.stdout.write("Resulting file moved to %s" % fp)
        return {'filepath': fp}

    return _executor('taxonomy',
                     {'counts': counts.fillna(0.0),
                      'metadata': metadata,
                      'taxonomy': taxonomy},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=ppn,
                     environment=settings.QIIME2_ENV,
                     **executor_args)


def trainGG138(fp_basedir_taxonomy='/vol/jlab/MicrobiomeAnalyses/References/gg_13_8_otus', region='515f-806r', fp_result='./', ppn=20, pmem='4GB', **executor_args):
    """As qiime2.org does not offer new versions of GG13.8 pre-trained classifier,
       we need to do this by ourselves to remain in sync with used sklearn version

    Paramaters
    ----------
    fp_basedir_taxonomy : str
        Path to GreenGenes1 base directory. Expected sub-directories are "rep_set" and "taxonomy".
    region : str
        Restrict to certrain variable regions. Use None for full length sequences.
    fp_result : str
        Target filepath to which classifier shall be saved.

    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose,
        dirty

    Returns
    -------
    """
    if region not in ['515f-806r', None]:
        raise ValueError("Unknown variable region, i.e. no primer seqs defined!")

    def pre_execute(workdir, args):
        assert(_md5(args['fp_raw_seqs']) == 'e5b6dd84844118591f3d9e9b6a77a846')

        assert(_md5(args['fp_raw_taxonomy']) == 'ab48d5d4773b7f5d6b0562938d8858fb')

    def commands(workdir, ppn, args):
        commands = []

        fp_seq = workdir+'/99_otus.qza'
        fp_tax = workdir+'/99_otu_taxonomy.qza'
        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--type "FeatureData[Sequence]" '
             '--output-path %s') %
            (args['fp_raw_seqs'], fp_seq))
        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--input-format HeaderlessTSVTaxonomyFormat '
             '--type "FeatureData[Taxonomy]" '
             '--output-path %s') %
            (args['fp_raw_taxonomy'], fp_tax))
        if region is not None:
            fp_seq = workdir+'/derep_seqs.qza'
            fp_tax = workdir+'/derep_99_otu_taxonomy.qza'
            commands.append(
                ('qiime feature-classifier extract-reads '
                 '--i-sequences %s '
                 '--p-f-primer "GTGCCAGCMGCCGCGGTAA" '
                 '--p-r-primer "GGACTACHVGGGTWTCTAAT" '
                 '--p-trim-right 0 '
                 '--p-trunc-len 0 '
                 '--p-trim-left 0 '
                 '--p-identity 0.8 '
                 '--p-min-length 50 '
                 '--p-max-length 0 '
                 '--p-batch-size "auto" '
                 '--p-read-orientation "both" '
                 '--p-n-jobs %i '
                 '--o-reads %s '
                ) %
                (workdir+'/99_otus.qza', ppn, workdir+'/extracted_seqs.qza'))
            commands.append(
                ('qiime rescript dereplicate '
                 '--i-sequences %s '
                 '--i-taxa %s '
                 '--p-mode "uniq" '
                 '--p-perc-identity 1 '
                 '--p-rank-handles domain phylum class order family genus species '
                 '--p-derep-prefix false '
                 '--p-threads %i '
                 '--o-dereplicated-sequences %s '
                 '--o-dereplicated-taxa %s'
                ) %
                (workdir+'/extracted_seqs.qza', workdir+'/99_otu_taxonomy.qza', ppn, fp_seq, fp_tax))
        commands.append(
            ('qiime rescript evaluate-fit-classifier '
             '--i-sequences %s '
             '--i-taxonomy %s '
             '--p-reads-per-batch "auto" '
             '--p-confidence 0.7 '
             '--p-n-jobs %i '
             '--o-classifier %s '
             '--o-evaluation %s '
             '--o-observed-taxonomy %s '
            ) %
            (fp_seq, fp_tax, ppn,
             workdir+'/classifier.qza', workdir+'/evaluation.qzv', workdir+'/observed_taxonomy.qza'))

        return commands

    def post_execute(workdir, args):
        results = dict()

        version_q2 = None
        version_sklearn = None
        with open(workdir + '/conda_info.txt', 'r') as f:
            for line in f.readlines():
                if line.startswith('# packages in environment'):
                    version_q2 = os.path.basename(line.split()[-1]).replace(':', '')
                elif line.startswith('scikit-learn'):
                    version_sklearn = line.split()[1]

        results['filename'] = '%s_%s-nb-classifier_%s_sklearn%s.qza' % (os.path.basename(fp_basedir_taxonomy).replace('_otus', '-99'), 'fulllength' if region is None else region, version_q2, version_sklearn)
        with open(workdir+'/classifier.qza', "rb") as f:
            results['file'] = f.read()

        return results

    def post_cache(cache_results):
        fp_classifier = os.path.join(fp_result, cache_results['results']['filename'])
        if not os.path.exists(fp_classifier):
            with open(fp_classifier, 'wb') as f:
                f.write(cache_results['results']['file'])
            print("stored classifier artifact to %s" % fp_classifier)
        else:
            print("classifier artifact %s already existed." % fp_classifier)

        return cache_results

    return _executor('traingg138',
                     {'fp_raw_seqs': os.path.abspath(os.path.join(fp_basedir_taxonomy, 'rep_set/99_otus.fasta')),
                      'fp_raw_taxonomy': os.path.abspath(os.path.join(fp_basedir_taxonomy, 'taxonomy/99_otu_taxonomy.txt')),
                      'region': region,
                     },
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=settings.QIIME2_ENV,
                     ppn=ppn,
                     pmem=pmem,
                     **executor_args)



def sortmerna(sequences,
              reference='/projects/emp/03-otus/reference/97_otus.fasta',
              sortmerna_db='/projects/emp/03-otus/reference/97_otus.idx',
              ppn=5, pmem='20GB', walltime='2:00:00', **executor_args):
    """Assigns closed ref GreenGenes OTUids to sequences.

    Parameters
    ----------
    sequences : Pd.Series
        Set of sequences with header as index and nucleotide sequences as
        values.
    reference : filename
        Default: /projects/emp/03-otus/reference/97_otus.fasta
        Multiple fasta collection that serves as reference for sortmerna
        homology searches.
    sortmerna_db : filename
        Default: /projects/emp/03-otus/reference/97_otus.idx
        Can point to a precompiled reference DB. Make sure it matches your
        reference collection! Saves ~25min compute.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    """
    def pre_execute(workdir, args):
        # store all unique sequences to a fasta file
        file_fragments = workdir + '/sequences.mfa'
        file_mapping = workdir + '/headermap.tsv'
        f = open(file_fragments, 'w')
        m = open(file_mapping, 'w')
        for i, (header, sequence) in enumerate(args['seqs'].items()):
            f.write('>%s\n%s\n' % ('seq_%i' % i, sequence))
            m.write('seq_%i\t%s\n' % (i, header))
        f.close()
        m.close()

    def commands(workdir, ppn, args):
        commands = []
        precompileddb = ''
        if args['sortmerna_db'] is not None:
            precompileddb = ' --sortmerna_db %s ' % args['sortmerna_db']
        commands.append(('pick_otus.py '
                         '-m sortmerna '
                         '-i %s '
                         '-r %s '
                         '%s'
                         '-o %s '
                         '--sortmerna_e_value 1 '
                         '-s 0.97 '
                         '--threads %i '
                         '--suppress_new_clusters ') % (
            workdir + '/sequences.mfa',
            args['reference'],
            precompileddb,
            workdir + '/sortmerna/',
            ppn))
        return commands

    def post_execute(workdir, args):
        assignments = []

        # parse header mapping file
        hmap = pd.read_csv(workdir + '/headermap.tsv', sep='\t', header=None,
                           index_col=0)
        # parse sucessful sequence to OTU assignments
        f = open(workdir+'/sortmerna/sequences_otus.txt', 'r')
        for line in f.readlines():
            parts = line.rstrip().split('\t')
            for header in parts[1:]:
                assignments.append({'otuid': parts[0],
                                    'header': hmap.loc[header].iloc[0]})
        f.close()

        # parse failed sequences
        f = open(workdir+'/sortmerna/sequences_failures.txt', 'r')
        for line in f.readlines():
            assignments.append({'header': hmap.loc[line.rstrip()].iloc[0]})
        f.close()

        return pd.DataFrame(assignments).set_index('header')

    if not os.path.exists(reference):
        raise ValueError('Reference multiple fasta file "%s" does not exist!' %
                         reference)

    if sortmerna_db is not None:
        if not os.path.exists(sortmerna_db+'.stats'):
            sys.stderr.write('Could not find SortMeRNA precompiled DB. '
                             'I continue by creating a new DB.')
    # core dump with 8GB with 10 nodes, 4h
    # trying 20GB with 10 nodes ..., 4h (long wait for scheduler)
    # trying 20GB with 5 nodes, 2h ...
    return _executor('sortmerna',
                     {'seqs': sequences.drop_duplicates().sort_index(),
                      'reference': reference,
                      'sortmerna_db': sortmerna_db},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=ppn,
                     pmem=pmem,
                     walltime=walltime,
                     **executor_args)
