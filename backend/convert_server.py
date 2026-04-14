from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import json
import os
import subprocess
import zipfile
import traceback
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def rebuild_model_from_tfjs(model_json_path, weights_bin_path, saved_model_dir):
    import tensorflow as tf
    import struct

    with open(model_json_path, 'r') as f:
        topology = json.load(f)

    print(f"topology keys: {list(topology.keys())}")

    # Handle both TF.js formats
    if 'modelTopology' in topology:
        model_config     = topology['modelTopology']
        weights_manifest = topology.get('weightsManifest', [])
    else:
        model_config     = topology
        weights_manifest = []

    print(f"model_config keys: {list(model_config.keys())}")
    print(f"weights_manifest groups: {len(weights_manifest)}")

    # Build model from config
    model = tf.keras.models.model_from_json(json.dumps(model_config))
    print(f"Model layers: {len(model.layers)}")

    # Load weights binary
    with open(weights_bin_path, 'rb') as f:
        weights_data = f.read()
    print(f"weights_data size: {len(weights_data)} bytes")

    # Get weight specs
    weight_specs = []
    if weights_manifest:
        for group in weights_manifest:
            for spec in group.get('weights', []):
                weight_specs.append(spec)
        print(f"Weight specs from manifest: {len(weight_specs)}")
    else:
        print("No weightsManifest — inferring from model layers")
        for layer in model.layers:
            for w in layer.weights:
                weight_specs.append({
                    'name':  w.name,
                    'shape': w.shape.as_list(),
                    'dtype': w.dtype.name
                })
        print(f"Inferred weight specs: {len(weight_specs)}")

    # Parse weights from binary
    weights = []
    offset  = 0
    for spec in weight_specs:
        dtype = spec.get('dtype', 'float32')
        shape = spec.get('shape', [])

        num_elements = 1
        for dim in shape:
            if dim is not None and dim > 0:
                num_elements *= dim

        if dtype == 'float32':
            byte_count = num_elements * 4
            fmt        = f'{num_elements}f'
        elif dtype == 'int32':
            byte_count = num_elements * 4
            fmt        = f'{num_elements}i'
        else:
            byte_count = num_elements * 4
            fmt        = f'{num_elements}f'

        if offset + byte_count > len(weights_data):
            print(f"WARNING: not enough bytes for {spec.get('name','?')}")
            break

        values = struct.unpack(fmt, weights_data[offset:offset + byte_count])
        arr    = np.array(values, dtype=np.float32).reshape(shape)
        weights.append(arr)
        offset += byte_count
        print(f"Loaded: {spec.get('name','?')} shape={shape}")

    print(f"Total weights loaded: {len(weights)}")

    model.set_weights(weights)
    print("Weights set OK")

    model.save(saved_model_dir)
    print(f"SavedModel saved: {saved_model_dir}")
    return model


@app.post("/convert")
async def convert(
    model_json:  UploadFile = File(...),
    weights_bin: UploadFile = File(...),
    labels:      str        = Form(...),
):
    tmpdir = tempfile.mkdtemp()
    try:
        model_json_bytes  = await model_json.read()
        weights_bin_bytes = await weights_bin.read()
        label_list        = json.loads(labels)

        model_json_path  = os.path.join(tmpdir, 'model.json')
        weights_bin_path = os.path.join(tmpdir, 'weights.bin')
        labels_path      = os.path.join(tmpdir, 'labels.txt')
        saved_model_dir  = os.path.join(tmpdir, 'saved_model')
        onnx_path        = os.path.join(tmpdir, 'model.onnx')
        kmodel_path      = os.path.join(tmpdir, 'model.kmodel')
        zip_path         = os.path.join(tmpdir, 'k230_model.zip')

        # Save files
        topology = json.loads(model_json_bytes)
        with open(model_json_path, 'w') as f:
            json.dump(topology, f)
        with open(weights_bin_path, 'wb') as f:
            f.write(weights_bin_bytes)
        with open(labels_path, 'w') as f:
            for label in label_list:
                f.write(label.strip() + '\n')

        print(f"[1/4] Files saved. Labels: {label_list}")
        print(f"weights.bin size: {len(weights_bin_bytes)} bytes")

        # Step 1: Rebuild model
        print("[2/4] Rebuilding model from TF.js artifacts...")
        try:
            rebuild_model_from_tfjs(
                model_json_path,
                weights_bin_path,
                saved_model_dir
            )
        except Exception as e:
            traceback.print_exc()
            return JSONResponse(
                status_code=500,
                content={"error": f"Model rebuild failed: {str(e)}"}
            )

        # Step 2: SavedModel → ONNX
        print("[3/4] SavedModel → ONNX...")
        r2 = subprocess.run([
            'python', '-m', 'tf2onnx.convert',
            '--saved-model', saved_model_dir,
            '--output', onnx_path,
            '--opset', '13',
        ], capture_output=True, text=True, timeout=120)

        print("tf2onnx stdout:", r2.stdout)
        print("tf2onnx stderr:", r2.stderr)

        if r2.returncode != 0:
            return JSONResponse(
                status_code=500,
                content={"error": f"ONNX failed: {r2.stderr}"}
            )

        onnx_size = os.path.getsize(onnx_path)
        print(f"ONNX OK size={onnx_size} bytes")

        # Step 3: ONNX → kmodel
        print("[4/4] ONNX → kmodel...")
        r3 = subprocess.run([
            'python', '/app/nncase_compile.py',
            onnx_path,
            kmodel_path,
        ], capture_output=True, text=True, timeout=300)

        print("nncase stdout:", r3.stdout)
        print("nncase stderr:", r3.stderr)

        if r3.returncode != 0:
            return JSONResponse(
                status_code=500,
                content={
                    "error":  "kmodel compilation failed",
                    "details": r3.stderr,
                    "stdout":  r3.stdout
                }
            )

        if not os.path.exists(kmodel_path):
            return JSONResponse(
                status_code=500,
                content={"error": "kmodel file not created"}
            )

        kmodel_size = os.path.getsize(kmodel_path)
        print(f"kmodel size={kmodel_size} bytes")

        if kmodel_size < 100:
            return JSONResponse(
                status_code=500,
                content={"error": f"kmodel too small: {kmodel_size} bytes"}
            )

        # Pack into zip
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(kmodel_path, 'model.kmodel')
            zf.write(labels_path, 'labels.txt')

        print("Zip created OK")

        return FileResponse(
            path=zip_path,
            media_type='application/zip',
            filename='k230_model.zip',
        )

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/test-conversion")
async def test_conversion():
    tmpdir = tempfile.mkdtemp()
    try:
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Dense(
                100, activation='relu', input_shape=(256,)
            ),
            tf.keras.layers.Dense(2, activation='softmax')
        ])
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy'
        )

        saved_dir   = os.path.join(tmpdir, 'saved_model')
        onnx_path   = os.path.join(tmpdir, 'test.onnx')
        kmodel_path = os.path.join(tmpdir, 'test.kmodel')

        model.save(saved_dir)

        r1 = subprocess.run([
            'python', '-m', 'tf2onnx.convert',
            '--saved-model', saved_dir,
            '--output', onnx_path,
            '--opset', '13'
        ], capture_output=True, text=True)

        if r1.returncode != 0:
            return {"step": "onnx", "error": r1.stderr}

        r2 = subprocess.run([
            'python', '/app/nncase_compile.py',
            onnx_path, kmodel_path
        ], capture_output=True, text=True)

        if r2.returncode != 0:
            return {
                "step":   "kmodel",
                "error":  r2.stderr,
                "stdout": r2.stdout
            }

        kmodel_size = os.path.getsize(kmodel_path) \
            if os.path.exists(kmodel_path) else 0

        return {
            "status":        "ok",
            "onnx_size":     os.path.getsize(onnx_path),
            "kmodel_size":   kmodel_size,
            "nncase_stdout": r2.stdout
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}