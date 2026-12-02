import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from candidate_retrieval import CandidateRetriever, candidate_retrieval


def record(api, doc, **extra):
    return {"api": api, "doc": doc, "kind": "callable", "signature": "", "definition_module": "torch" if api.startswith("torch") else "tensorflow", **extra}


class CandidateRetrievalTests(unittest.TestCase):
    def test_alias_docs_are_resolved_before_lexical_scoring(self):
        docs = {"apis": {
            "tf.clip_by_value": record("tf.clip_by_value", "Clips tensor values into a minimum and maximum interval."),
            "torch.clip": record("torch.clip", "clip(input, min, max) -> Tensor\n\nAlias for :func:`torch.clamp`."),
            "torch.clamp": record("torch.clamp", "Clamps tensor elements into the interval between minimum and maximum."),
            "torch.sin": record("torch.sin", "Returns the trigonometric sine of each floating point element."),
        }}
        rows = candidate_retrieval("tf.clip_by_value", docs)
        clip = next(r for r in rows if r["api"] == "torch.clip")
        self.assertEqual(clip["evidence"]["aliases_resolved"], ["torch.clamp"])
        self.assertIn("Clamps", clip["doc"])
        self.assertLess(next(i for i,r in enumerate(rows) if r["api"]=="torch.clamp"),next(i for i,r in enumerate(rows) if r["api"]=="torch.sin"))

    def test_forwarding_method_documentation_does_not_hide_scalar_equality(self):
        docs = {"apis": {
            "tf.math.equal": record("tf.math.equal", "Returns element-wise equality between x and y as Boolean values."),
            "torch.Tensor.equal": record("torch.Tensor.equal", "equal(other) -> bool\n\nSee :func:`torch.equal`"),
            "torch.equal": record("torch.equal", "True if two tensors have the same size and elements, False otherwise."),
            "torch.eq": record("torch.eq", "Computes element-wise equality and returns a Boolean tensor."),
        }}
        rows = candidate_retrieval("tf.math.equal", docs)
        self.assertEqual(rows[0]["api"], "torch.eq")
        scalar = next(r for r in rows if r["api"] == "torch.Tensor.equal")
        self.assertTrue(scalar["component_scores"]["penalties"])

    def test_dtype_overload_is_retrievable_beyond_shape_summary(self):
        docs = {"apis": {
            "tf.bitcast": record("tf.bitcast", "Bitcasts a tensor to a different data type without changing its buffer."),
            "torch.Tensor.view": record("torch.Tensor.view", "view(*shape) -> Tensor\n\nReturns a tensor with the same data but a different shape.\n\n" + "Shape examples. "*120 + "\n\nview(dtype) -> Tensor\n\nReturns a tensor with the same data but a different dtype."),
            "torch.Tensor.to": record("torch.Tensor.to", "Performs tensor dtype conversion, changing values to the destination data type."),
        }}
        rows = candidate_retrieval("tf.bitcast", docs)
        self.assertEqual(rows[0]["api"], "torch.Tensor.view")
        self.assertIn("dtype_reinterpretation", rows[0]["component_scores"]["concepts"])

    def test_dtype_contrast_example_does_not_redefine_bitcast_as_conversion(self):
        docs = {"apis": {
            "tf.bitcast": record("tf.bitcast", "Bitcasts a tensor to a different type without copying data.\n\nUnlike cast, dtype conversion changes the values."),
            "torch.Tensor.view": record("torch.Tensor.view", "view(dtype) -> Tensor\n\nReturns a tensor with the same data but a different dtype."),
            "torch.Tensor.to": record("torch.Tensor.to", "Performs tensor dtype conversion to another dtype."),
        }}
        rows = candidate_retrieval("tf.bitcast", docs)
        conversion = next(r for r in rows if r["api"]=="torch.Tensor.to")
        self.assertNotIn("dtype_conversion", conversion["component_scores"]["concepts"])
        self.assertEqual(rows[0]["api"], "torch.Tensor.view")

    def test_helpers_types_and_signature_only_artifacts_are_removed(self):
        docs = {"apis": {
            "tf.cast": record("tf.cast", "Casts a tensor to a different dtype."),
            "torch.Tensor.to": record("torch.Tensor.to", "Performs tensor dtype conversion to the requested dtype."),
            "torch.can_cast": record("torch.can_cast", "Determines whether conversion from one dtype to another is allowed."),
            "torch.sym_float": record("torch.sym_float", "Casts a symbolic shape integer to a float."),
            "torch.parser_helper": record("torch.parser_helper", "parser_helper(arg0: str, arg1: int) -> bool"),
            "torch.foreign_helper": record("torch.foreign_helper", "Casts dtype to a Python builtin integer.", definition_module="builtins"),
            "torch.DType": record("torch.DType", "Represents the data type of tensor elements.", kind="class"),
        }}
        rows = candidate_retrieval("tf.cast", docs)
        self.assertEqual([r["api"] for r in rows], ["torch.Tensor.to"])

    def test_exclusive_range_is_ranked_ahead_of_inclusive_same_name(self):
        docs = {"apis": {
            "tf.range": record("tf.range", "Creates values from start up to but not including limit."),
            "torch.range": record("torch.range", "Returns a sequence with both endpoints inclusive."),
            "torch.arange": record("torch.arange", "Returns a sequence from start up to but not including end."),
        }}
        rows = candidate_retrieval("tf.range", docs)
        self.assertEqual(rows[0]["api"], "torch.arange")

    def test_reviewed_anchor_is_evidence_and_unreviewed_pair_is_not_promoted(self):
        docs = {"apis": {
            "tf.abs": record("tf.abs", "Computes elementwise absolute values of numeric inputs."),
            "torch.abs": record("torch.abs", "Computes the absolute value of each tensor element."),
            "torch.fake": record("torch.fake", "Computes a different operation for numeric inputs."),
        }}
        anchors = {"pairs": [
            {"tf_api":"tf.abs","pytorch_api":"torch.abs","reviewed":True,"approved":True,"reason":"same absolute-value family"},
            {"tf_api":"tf.abs","pytorch_api":"torch.fake","reviewed":False,"approved":False},
        ]}
        rows = candidate_retrieval("tf.abs", docs, anchors=anchors)
        self.assertTrue(rows[0]["reviewed_anchor"])
        self.assertFalse(next(r for r in rows if r["api"]=="torch.fake")["reviewed_anchor"])

    def test_unknown_source_and_zero_limit_produce_no_candidates(self):
        docs = {"apis":{"tf.abs":record("tf.abs","Returns absolute values of input elements."),"torch.abs":record("torch.abs","Returns absolute values of input elements.")}}
        retriever = CandidateRetriever(docs)
        self.assertEqual(retriever.retrieve("tf.missing"), [])
        self.assertEqual(retriever.retrieve("tf.abs",0), [])

    def test_frozen_public_docs_include_useful_different_name_candidates(self):
        root = Path(__file__).resolve().parents[1]
        docs, anchors = root/"data/crossprobe_public_docs_v2.json", root/"data/anchor_reviewed_v2.json"
        if not docs.exists():
            self.skipTest("Frozen documentation fixture is absent")
        retriever = CandidateRetriever(docs, anchors)
        expected_families = {
            "tf.cast":{"torch.Tensor.to","torch.Tensor.type_as"},
            "tf.math.equal":{"torch.eq","torch.Tensor.eq"},
            "tf.math.reduce_sum":{"torch.sum","torch.Tensor.sum"},
            "tf.nn.max_pool":{"torch.nn.functional.max_pool2d","torch.nn.MaxPool2d"},
            "tf.transpose":{"torch.permute","torch.Tensor.permute"},
            "tf.bitcast":{"torch.Tensor.view"},
            "tf.clip_by_value":{"torch.clamp","torch.clip","torch.Tensor.clamp"},
        }
        for source, valid_candidates in expected_families.items():
            with self.subTest(source=source):
                names = {r["api"] for r in retriever.retrieve(source,12)}
                self.assertTrue(names & valid_candidates)


if __name__ == "__main__":
    unittest.main()
