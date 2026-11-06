import json

samples = []
with open(r'firmware\aura_edge_inference\benchmark_windows.h', 'r') as f:
    text = f.read()

chunks = text.split('{"')
for c in chunks[1:7]:
    label = c.split('"')[0]
    rest = c.split('"')[1]
    parts = rest.split('{')
    hdr = parts[0].strip().strip(',').split(',')
    true_class = int(hdr[0].strip())
    energy = float(hdr[1].strip().rstrip('f'))
    
    raw_str = parts[1].split('}')[0]
    raw_floats = [float(x.strip().rstrip('f')) for x in raw_str.replace('\n', ' ').split(',') if x.strip()]
    # downsample from 1024 to 256 for smooth 60fps web rendering
    step = len(raw_floats) // 256
    downsampled = [round(raw_floats[i], 2) for i in range(0, len(raw_floats), step)][:256]
    samples.append({
        'label': label,
        'true_class': true_class,
        'energy': round(energy, 2),
        'waveform': downsampled
    })

print(f"Parsed {len(samples)} samples successfully.")
with open('dashboard_samples.json', 'w') as out:
    json.dump(samples, out)
print("Saved dashboard_samples.json")
