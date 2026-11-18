import sys, nfstream
for src in sys.argv[1:]:
    df = nfstream.NFStreamer(source=src, idle_timeout=120, active_timeout=1800, n_meters=1, statistical_analysis=False, decode_tunnels=True).to_pandas()
    print(src, "flows", len(df), "single-packet share", round(float((df['bidirectional_packets'] == 1).mean()), 4), "packets", int(df['bidirectional_packets'].sum()), flush=True)
