import os
import numpy as np
from glob import glob
import pandas as pd
from sys import stderr

from skbio import DNA
from skbio.io import read

from ggmap import settings
from ggmap.execute import _executor


def _read_mapping(fp_mapping):
    """Parses minimap2 result tables."""

    mapping = pd.read_csv(fp_mapping, sep="\t", names=[
        "Query sequence name",
        "Query sequence length",
        "Query start coordinate",
        "Query end coordinate",
        "same strand",
        "Target sequence name",
        "Target sequence length",
        "Target start coordinate on the original strand",
        "Target end coordinate on the original strand",
        "Number of matching bases in the mapping",
        "Number bases, including gaps, in the mapping",
        "Mapping quality", "1", "2", "3", "4", "5", "6"], dtype={"Query sequence name": str})
    # assert len((set(mapping['Query sequence name'].unique()) | set(['NODE_39043_length_239_cov_69.022472_g38529_i0', 'NODE_42406_length_173_cov_2.026786_g41892_i0'])) ^ set(contigs.index)) == 0, "not all contigs occur in mapping!"
    # sometimes multiple hits for the same query & target are listed. Dereplicate those by preferring:
    #   1. hits with more matches
    #   2. hits with higher mapping quality
    mapping = mapping.sort_values(by=['Number of matching bases in the mapping', 'Mapping quality'], ascending=[False, False]).groupby(['Query sequence name', 'Target sequence name']).head(1)
    mapping['Target coverage'] = mapping['Number of matching bases in the mapping'] / mapping['Target sequence length']
    mapping['Query coverage'] = mapping['Number of matching bases in the mapping'] / mapping['Query sequence length']

    return mapping


def assembler_performance_summary(x, verbose=stderr):
    """Given a reference and minimap2 results, this function gives a quick & dirty summary of assembler performance.
    """
    if x['results'] is not None:
        trim_lenth = int(x['results']['input_stats']['trim length'].unique()[0])
        mapping = x['results']['mapping']
        good = mapping[(mapping['Target coverage'] >= 0.95) & (mapping['Query coverage'] >= 0.95)]
        if (verbose is not None) and (verbose is not False):
            verbose.write('% 5i of % 5i transcripts recovered (95%% coverage) with %ibp reads.\n' % (
                good['Target sequence name'].unique().shape[0], x['results']['num_reference_transcripts'], trim_lenth
            ))


def dbg(fps_fastq, read_len, fp_reference,
        ppn={'pre': 1, 'main': 64, 'post': 10},
        pmem={'pre': '2GB', 'main': '%iGB' % int(np.ceil(480/64)), 'post': '10GB'},
        walltime={'pre': '1:59:59', 'main': '3:59:59', 'post': '0:29:29'},
        environment=settings.SPIKE_ENV, **executor_args):
    """use DBG to assembly metaT data

    Parameters
    ----------

    """
    def pre_execute(workdir, args):
        with open(os.path.join(workdir, 'commands_pre.txt'), 'w') as f:
            for fp_input in args['fps_inputs']:
                f.write(fp_input + "\n")
        with open(os.path.join(workdir, 'count_reads.awk'), 'w') as f:
            f.write("""
{
    sum += $2
    n++
}
END {
    print "Number of reads:", n
    print "Total bases:", sum
    print "Mean read length:", sum/n
}
""")
        os.makedirs(os.path.join(workdir, 'trim_%i' % args['read_len']), exist_ok=True)

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        commands['pre'].append('var_infile=`head -n ${%s} %s/commands_pre.txt | tail -n 1 | cut -f 1`' % (settings.VARNAME_PBSARRAY, workdir))
        commands['pre'].append('zcat $var_infile | md5sum > %s/`basename ${var_infile}`.md5' % workdir)
        commands['pre'].append('seqtk comp $var_infile | awk -f %s/count_reads.awk > %s/`basename ${var_infile}`.stats' % (workdir, workdir))
        dir_tmp_infiles = None
        if args['read_len'] is None:
            dir_tmp_infiles = "inputfiles"
            commands['pre'].append('cp $var_infile | %s/%s/`basename ${var_infile}`' % (workdir, dir_tmp_infiles))
        else:
            dir_tmp_infiles = "trim_%i" % args['read_len']
            commands['pre'].append('seqtk trimfq -L %i $var_infile | gzip > %s/%s/`basename ${var_infile}`' % (args['read_len'], workdir, dir_tmp_infiles))

        #totmem = int(pmem['main'].replace('GB', '')) #int((float(pmem['main'].replace('GB', '')) / float(ppn['main'])) * 1.1)
        dir_tmp_infiles = "FAIL"
        cmd  = '/vol/jlab/tlin/software/bin/dbg '
        cmd += '-i %s ' % ' '.join(map(lambda x: os.path.abspath(os.path.join(workdir, dir_tmp_infiles, os.path.basename(x))), args['fps_inputs']))
        cmd += '-t %s ' % ' '.join(list(map(lambda x: 'group1' if 'group_1' in x else 'group2', args['fps_inputs']))) # tags
        cmd += '-r %i ' % int(float(ppn['main'] * int(pmem['main'].replace('GB', ''))) * 0.9)     # memory size for graph construction in GB
        cmd += '-g '                 # input file is comressed as .gz
        cmd += '-k kmer32 '          # k for k-mer length
        cmd += '--format gfa '       # output graph format
        cmd += '--paths '            # calculate and print max paths to fasta file
        cmd += '--threads %i ' % ppn['main'] # thread count for parts that support multithreading
        cmd += '--out "%s/dbg.result"' % workdir
        commands['main'].append(cmd)

        if args['fp_reference'] is not None:
            commands['post'].append(r'cat %s/dbg.result.fasta | sed "%s" > %s/dbg.result.renamed.fasta' % (workdir, r's/^>path[[:space:]]/>path/g', workdir))
            commands['post'].append('/vol/jlab/bin/minimap2 -t %i %s %s/dbg.result.renamed.fasta > %s/%s.minimap2.tsv' % (
                ppn['post'], args['fp_reference'], workdir, workdir, os.path.basename(args['fp_reference'])
            ))

        return commands

    def post_execute(workdir, args):
        results = dict()

        # collect information about fastq input files
        def _fp2name(fp):
            base = os.path.basename(fp)
            parts = base.split('.fastq.')[0].split('_')
            samplename = '_'.join(parts[:-1])
            direction = parts[-1]
            return samplename, direction

        checksums = dict()
        for fp in glob(os.path.join(workdir, '*.md5')):
            with open(fp, 'r') as f:
                checksums[(_fp2name(fp))] = f.readlines()[0].split()[0]
        checksums = pd.Series(checksums).rename('fastq input content md5')

        stats = []
        for fp in glob(os.path.join(workdir, '*.stats')):
            with open(fp, 'r') as f:
                name, d = _fp2name(fp)
                stats.append(pd.read_csv(fp, sep=':', header=None, index_col=0)[1].rename((name, d)))
        stats = pd.concat(stats, axis=1).T

        results['input_stats'] = stats.merge(checksums, left_index=True, right_index=True, how='outer')
        results['input_stats']['trim length'] = args['read_len']

        # DBG results
        fp_assembly = os.path.abspath(os.path.join(workdir, 'dbg.result.renamed.fasta'))
        with open(fp_assembly, 'r') as f:
            results['assembly'] = ''.join(f.readlines())

        # mapping results
        if args['fp_reference'] is not None:
            results['fp_reference'] = args['fp_reference']
            results['mapping'] = _read_mapping(glob(os.path.join(workdir, '*.minimap2.tsv'))[0])
            results['num_reference_transcripts'] = len(list(read(args['fp_reference'], format="fasta", constructor=DNA)))
        return results

    def post_cache(cache_results):
        if cache_results['cached_inputs']['fp_reference'] is not None:
            assembler_performance_summary(cache_results, executor_args.get('verbose', stderr))
        return cache_results

    return _executor('dbg',
                     {'fps_inputs': list(map(os.path.abspath, sorted(glob(fps_fastq + '*R?.fastq.gz')))),
                      'read_len': read_len,
                      'fp_reference': fp_reference},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     walltime=walltime,
                     array={'pre': len(glob(fps_fastq + '*R?.fastq.gz')), 'main': 1, 'post': 1},
                     **executor_args)


def rnaspades(fps_r1, fps_r2, workdir,
              totalmemory=120, ppn=64, environment='ggmap_spike'):
    # address input files: https://ablab.github.io/spades/running.html#input-data
    fp_yaml = os.path.join(workdir, 'job.yaml')
    with open(fp_yaml, 'w') as f:
        f.write(yaml.dump([{'left reads': fps_r1, 'right reads': fps_r2, 'type': "paired-end", 'orientation': "fr"}]) + '\n')

    fp_output = os.path.join(workdir, 'soft_filtered_transcripts.fasta')

    cmd = "/vol/jlab/bin/rnaspades.py"
    cmd += ' --dataset %s ' % fp_yaml
    cmd += ' --threads %i ' % ppn
    cmd += ' --tmp-dir /tmp '
    cmd += ' --memory %i ' % totalmem
    cmd += ' -o %s/ ' % workdir

    return {'commands': [cmd], 'fp_output': fp_output,
            'environment': environment, 'ppn': ppn, 'totalmemory': totalmem}
