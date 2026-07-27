import ast
from datetime import datetime, timezone
from pathlib import Path
import random
import tempfile
import unittest
import subprocess
import sys
import os
import json
from unittest import mock
from experiments_lab.pretest.reproducibility import *

class ReproducibilityTest(unittest.TestCase):
    def config(self): return ExperimentConfig(1,"x","PRE-03",ExecutionProfile.TINY,0,0,"artifacts/x",(ConfigSection("z",1,{"b":[1]}),ConfigSection("a",1,{"x":True}),))
    def test_config_json_and_validation(self):
        config=self.config(); self.assertEqual(from_json(to_json(config)),config)
        self.assertEqual(config.sections[0].name,"a")
        with self.assertRaises(ValueError): ExperimentConfig(1,"x","t",ExecutionProfile.TINY,0,0,"../bad")
        with self.assertRaises(ValueError): ExperimentConfig(1,"x","t",ExecutionProfile.TINY,True,0,"out")
        with self.assertRaises(ValueError): from_json('{"schema_version":1,"schema_version":1}')
        self.assertEqual(read_json(Path("configs/pretest/tiny.json")).execution_profile,ExecutionProfile.TINY)
    def test_seed_digest_and_random(self):
        self.assertEqual(derive_seed(0,"a"),derive_seed(0,"a"))
        self.assertNotEqual(derive_seed(0,"a"),derive_seed(0,"b"))
        self.assertNotEqual(derive_seed(0,"a",0),derive_seed(0,"a",1))
        state=random.getstate(); self.assertEqual(make_random(1,"x").random(),make_random(1,"x").random()); self.assertEqual(random.getstate(),state)
        self.assertEqual(canonical_digest(self.config()),canonical_digest(self.config()))
        self.assertEqual(derive_content_id("run",{"x":1}),derive_content_id("run",{"x":1}))
    def test_seed_golden_vectors_and_invalid_inputs(self):
        vectors=((0,"generator.topology",0,15451835025845145430),(1,"generator.topology",0,5135379440930405679),(42,"generator.topology",0,8733562168656616161),(42,"generator.topology",1,3057679854064090504),(42,"oracle",0,865460681732616013),(18446744073709551615,"max",0,8816587874011869277))
        for seed, space, index, expected in vectors: self.assertEqual(derive_seed(seed,space,index),expected)
        for args in ((-1,"x",0),(1<<64,"x",0),(True,"x",0),(0," ",0),(0,"x",-1),(0,"x",True)):
            with self.assertRaises(ValueError): derive_seed(*args)
    def test_cross_process_and_strict_config(self):
        config=self.config(); expected=[derive_seed(42,"oracle"),canonical_digest(config),derive_content_id("x",{"a":1})]
        code="import json; from experiments_lab.pretest.reproducibility import *; c=ExperimentConfig(1,'x','PRE-03',ExecutionProfile.TINY,0,0,'artifacts/x',(ConfigSection('a',1,{'x':True}),ConfigSection('z',1,{'b':[1]}))); print(json.dumps([derive_seed(42,'oracle'),canonical_digest(c),derive_content_id('x',{'a':1})]))"
        child=subprocess.run([sys.executable,"-c",code],check=True,capture_output=True,text=True,encoding="utf-8",timeout=10)
        self.assertEqual(json.loads(child.stdout),expected)
        envelope=to_envelope(config)
        for key in ("extra","schema_version"): 
            broken=dict(envelope); broken[key]=2 if key=="extra" else 2
            with self.assertRaises(ValueError): from_envelope(broken)
        with self.assertRaises(ValueError): from_json('{"schema_version":1,"record_type":"experiment_config","payload":{"x":1,"x":2}}')
        with self.assertRaises(ValueError): ExperimentConfig(1,"x","t",ExecutionProfile.TINY,0,0,"C:\\out")
    def test_fingerprint_edges_and_ids(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            for directory in (first,second):
                root=Path(directory); (root/"b").mkdir(); (root/"a").mkdir(); (root/"b"/"x").write_text("x"); (root/"a"/"y").write_text("y")
            one=fingerprint_source(Path(first),(Path("b"),Path("a"))); two=fingerprint_source(Path(second),(Path("a"),Path("b")))
            self.assertEqual(one,two); os.utime(Path(first)/"a"/"y",(1,1)); self.assertEqual(one,fingerprint_source(Path(first),(Path("a"),Path("b"))))
            (Path(first)/"a"/"y").write_text("changed"); self.assertNotEqual(one,fingerprint_source(Path(first),(Path("a"),Path("b"))))
            with self.assertRaises(FileNotFoundError): fingerprint_source(Path(first),(Path("missing"),))
            with self.assertRaises(ValueError): fingerprint_source(Path(first),(Path("../escape"),))
        self.assertRegex(derive_content_id("kind",{"a":1}),r"^kind-[0-9a-f]{24}$")
        self.assertNotEqual(derive_content_id("a",{"x":1}),derive_content_id("b",{"x":1}))
    def test_manifest_strictness_symlink_and_atomic_failure(self):
        config=self.config(); digest="a"*64
        manifest=build_run_manifest(config,digest,datetime(2026,1,1,tzinfo=timezone.utc))
        self.assertEqual(from_json(to_json(manifest)),manifest)
        self.assertNotIn("path",manifest.environment.__dataclass_fields__)
        with self.assertRaises(ValueError): build_run_manifest(config,digest,datetime(2026,1,1))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/"file").write_text("x")
            try:
                (root/"link").symlink_to(root/"file")
            except OSError:
                pass
            else:
                with self.assertRaises(ValueError): fingerprint_source(root,(Path("link"),))
            destination=root/"manifest.json"
            with mock.patch("experiments_lab.pretest.reproducibility.json.os.replace",side_effect=OSError("fail")):
                with self.assertRaises(OSError): write_json(manifest,destination)
            self.assertEqual(list(root.glob(".pre03-*")),[])
            destination.write_text("bad")
            with self.assertRaises(ValueError): read_json(destination)
    def test_manifest_fingerprint_and_atomic_io(self):
        config=self.config()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/"a").mkdir(); (root/"a"/"x").write_text("x")
            digest=fingerprint_source(root,(Path("a"),)); self.assertEqual(digest,fingerprint_source(root,(Path("a"),)))
            manifest=build_run_manifest(config,digest,datetime(2026,1,1,tzinfo=timezone.utc)); path=root/"m.json"; write_json(manifest,path); self.assertEqual(read_json(path),manifest)
            self.assertEqual(manifest.identity.run_id,build_run_manifest(config,digest,datetime(2027,1,1,tzinfo=timezone.utc)).identity.run_id)
    def test_python_311(self):
        root=Path(__file__).parents[2]
        for path in (*root.joinpath("src").rglob("*.py"),*root.joinpath("tests").rglob("*.py")): ast.parse(path.read_text(encoding="utf-8"),feature_version=(3,11))
