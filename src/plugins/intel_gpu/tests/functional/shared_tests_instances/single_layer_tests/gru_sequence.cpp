// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <sstream>
#include <vector>
#include "single_op_tests/gru_sequence.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"
#include "common_test_utils/test_enums.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"

using ov::test::GRUSequenceTest;
using ov::test::InputShape;
using ov::test::utils::InputLayerType;
using ov::test::utils::SequenceTestsMode;

namespace {
        class GRUSequenceNoClipGPUTest : public GRUSequenceTest {};

        TEST_P(GRUSequenceNoClipGPUTest, InferenceKeepsSequencePrimitive) {
        run();
        ov::test::CheckNumberOfNodesWithType(compiledModel, "GRU_Seq", 1);
    }

    // GRUSequenceTest fills X, W, R and B with integers from 0 to 9. They saturate the update gate at 1, so the output is
    // the initial hidden state at every step, whatever X is. Values in [-1, 1] make the output depend on X.
    class GRUSequenceUnsaturatedGPUTest : public GRUSequenceTest {
    protected:
        void SetUp() override {
            GRUSequenceTest::SetUp();
            for (const auto& op : function->get_ordered_ops()) {
                if (ov::is_type<ov::op::v0::Constant>(op) && op->get_output_element_type(0).is_real()) {
                    const auto tensor = generate_tensor(op->get_output_element_type(0), op->get_output_shape(0));
                    ov::replace_node(op, std::make_shared<ov::op::v0::Constant>(tensor));
                }
            }

            const auto x = function->get_parameters()[0];
            if (x->get_partial_shape()[1].is_dynamic()) {
                // With a batch above 1, GRUSequence is kept only if its sequence lengths are the time dimension of X.
                const auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
                const auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(x);
                const auto batch = std::make_shared<ov::op::v8::Gather>(shape_of, ov::op::v0::Constant::create(ov::element::i32, {1}, {0}), axis);
                const auto time = std::make_shared<ov::op::v8::Gather>(shape_of, ov::op::v0::Constant::create(ov::element::i32, {1}, {1}), axis);
                const auto gru_sequence = function->get_results()[0]->get_input_node_shared_ptr(0);
                gru_sequence->input(2).replace_source_output(std::make_shared<ov::op::v3::Broadcast>(time, batch));
                function->validate_nodes_and_infer_types();
            }
        }

        void generate_inputs(const std::vector<ov::Shape>& target_shapes) override {
            inputs.clear();
            const auto& params = function->get_parameters();
            for (size_t i = 0; i < params.size(); ++i) {
                inputs.insert({params[i], generate_tensor(params[i]->get_element_type(), target_shapes[i])});
            }
        }

    private:
        ov::Tensor generate_tensor(const ov::element::Type& type, const ov::Shape& shape) {
            return ov::test::utils::create_and_fill_tensor_real_distribution(type, shape, -1.f, 1.f, ++m_seed);
        }

        int m_seed = 0;
    };

    TEST_P(GRUSequenceUnsaturatedGPUTest, InferenceKeepsSequencePrimitive) {
        run();
        // A bidirectional sequence is decomposed into a forward and a reverse one.
        const bool is_bidirectional = std::get<5>(GetParam()) == ov::op::RecurrentSequenceDirection::BIDIRECTIONAL;
        ov::test::CheckNumberOfNodesWithType(compiledModel, "GRU_Seq", is_bidirectional ? 2 : 1);
    }

    // X is the second half of a split along the channels. With a dynamic sequence length the split runs in place, and X is a
    // part of the split's input buffer: it has padding along the channels.
    class GRUSequencePaddedInputGPUTest : public GRUSequenceUnsaturatedGPUTest {
    protected:
        void SetUp() override {
            GRUSequenceUnsaturatedGPUTest::SetUp();
            const auto x = function->get_parameters()[0];
            const auto& shape = x->get_partial_shape();
            const auto wide_x = std::make_shared<ov::op::v0::Parameter>(x->get_element_type(), ov::PartialShape{shape[0], 1, shape[1], shape[2] * 2});
            const auto relu = std::make_shared<ov::op::v0::Relu>(wide_x);
            const auto split = std::make_shared<ov::op::v1::Split>(relu, ov::op::v0::Constant::create(ov::element::i32, {}, {3}), 2);
            const auto squeeze = std::make_shared<ov::op::v0::Squeeze>(split->output(1), ov::op::v0::Constant::create(ov::element::i32, {1}, {1}));
            x->output(0).replace(squeeze->output(0));
            function->replace_parameter(0, wide_x);
            function->validate_nodes_and_infer_types();
        }

        void generate_inputs(const std::vector<ov::Shape>& target_shapes) override {
            auto shapes = target_shapes;
            shapes[0] = {target_shapes[0][0], 1, target_shapes[0][1], target_shapes[0][2] * 2};
            GRUSequenceUnsaturatedGPUTest::generate_inputs(shapes);
        }
    };

    TEST_P(GRUSequencePaddedInputGPUTest, InferenceKeepsSequencePrimitive) {
        run();
        ov::test::CheckNumberOfNodesWithType(compiledModel, "GRU_Seq", 1);
    }

    // Runs the model after an export and import, where the GRU primitive is created from the blob.
    class GRUSequenceImportedGPUTest : public GRUSequenceUnsaturatedGPUTest {
    protected:
        void compile_model() override {
            GRUSequenceUnsaturatedGPUTest::compile_model();
            std::stringstream blob;
            compiledModel.export_model(blob);
            compiledModel = core->import_model(blob, targetDevice, configuration);
        }
    };

    TEST_P(GRUSequenceImportedGPUTest, InferenceKeepsSequencePrimitive) {
        run();
        ov::test::CheckNumberOfNodesWithType(compiledModel, "GRU_Seq", 1);
    }

    std::vector<SequenceTestsMode> mode{SequenceTestsMode::CONVERT_TO_TI_MAX_SEQ_LEN_CONST,
                                        SequenceTestsMode::CONVERT_TO_TI_RAND_SEQ_LEN_CONST,
                                        SequenceTestsMode::CONVERT_TO_TI_RAND_SEQ_LEN_PARAM,
                                        SequenceTestsMode::PURE_SEQ_RAND_SEQ_LEN_PARAM,
                                        SequenceTestsMode::PURE_SEQ_RAND_SEQ_LEN_CONST,
                                        SequenceTestsMode::PURE_SEQ};
    // output values increase rapidly without clip, so use only seq_lengths = 2

    const std::vector<std::vector<ov::Shape>> input_shapes_zero_clip_static = {
    // {batch, seq_lengths, input_size}, {batch, num_directions, hidden_size}, {batch},
        {{ 10, 2, 1}, { 10, 1, 1 }, { 10 }},
        {{ 10, 2, 1}, { 10, 1, 10 }, { 10 }},
    };
    const std::vector<std::vector<ov::Shape>> input_shapes_bidirect_zero_clip_static = {
        {{ 10, 2, 1}, { 10, 2, 1 }, { 10 }},
        {{ 10, 2, 1}, { 10, 2, 10 }, { 10 }},
    };
    const std::vector<std::vector<ov::Shape>> input_shapes_non_zero_clip_static = {
        {{ 10, 20, 1}, { 10, 1, 1 }, { 10 }},
        {{ 10, 20, 1}, { 10, 1, 10 }, { 10 }},
    };
    const std::vector<std::vector<ov::Shape>> input_shapes_bidirect_non_zero_clip_static = {
        {{ 10, 20, 1}, { 10, 2, 1 }, { 10 }},
        {{ 10, 20, 1}, { 10, 2, 10 }, { 10 }},
    };

    // Test case for GRUSequence onednn primitive
    std::vector<SequenceTestsMode> mode_onednn {SequenceTestsMode::PURE_SEQ};
    // Dynamic seq_length
    const std::vector<InputShape> input_shapes_b1 = {
        {{1, -1, 1}, {{1, 5, 1}}},
        {{1, 1, 1}, {{1, 1, 1}}},
        {{1}, {{1}}},
    };
    const std::vector<InputShape> input_shapes_b1_nontrivial = {
        {{1, -1, 4}, {{1, 5, 4}}},
        {{1, 1, 3}, {{1, 1, 3}}},
        {{1}, {{1}}},
    };
    const std::vector<InputShape> input_shapes_bidirect_b1 = {
        {{1, -1, 1}, {{1, 5, 1}}},
        {{1, 2, 1}, {{1, 2, 1}}},
        {{1}, {{1}}},
    };
    const std::vector<InputShape> input_shapes_bidirect_b1_nontrivial = {
        {{1, -1, 4}, {{1, 5, 4}}},
        {{1, 2, 3}, {{1, 2, 3}}},
        {{1}, {{1}}},
    };
    // {X}, {initial hidden state}, {sequence lengths}
    const std::vector<std::vector<InputShape>> input_shapes_unsaturated = {
        {{{}, {{1, 5, 4}}}, {{}, {{1, 1, 6}}}, {{}, {{1}}}},
        {{{}, {{3, 5, 4}}}, {{}, {{3, 1, 6}}}, {{}, {{3}}}},
        {{{3, -1, 4}, {{3, 5, 4}, {3, 2, 4}}}, {{3, 1, 6}, {{3, 1, 6}, {3, 1, 6}}}, {{3}, {{3}, {3}}}},
    };
    const std::vector<std::vector<InputShape>> input_shapes_bidirect_unsaturated = {
        {{{}, {{1, 5, 4}}}, {{}, {{1, 2, 6}}}, {{}, {{1}}}},
        {{{}, {{3, 5, 4}}}, {{}, {{3, 2, 6}}}, {{}, {{3}}}},
        {{{3, -1, 4}, {{3, 5, 4}, {3, 2, 4}}}, {{3, 2, 6}, {{3, 2, 6}, {3, 2, 6}}}, {{3}, {{3}, {3}}}},
    };
    const std::vector<std::vector<InputShape>> input_shapes_padded = {
        {{{1, -1, 4}, {{1, 5, 4}, {1, 2, 4}}}, {{1, 1, 6}, {{1, 1, 6}, {1, 1, 6}}}, {{1}, {{1}, {1}}}},
        {{{3, -1, 4}, {{3, 5, 4}, {3, 2, 4}}}, {{3, 1, 6}, {{3, 1, 6}, {3, 1, 6}}}, {{3}, {{3}, {3}}}},
    };
    const std::vector<InputShape> input_shapes_imported = {{{}, {{3, 5, 4}}}, {{}, {{3, 1, 6}}}, {{}, {{3}}}};
    std::vector<size_t> seq_lengths_zero_clip{2};
    std::vector<size_t> seq_lengths_clip_non_zero{20};
    std::vector<size_t> batch{10};
    std::vector<size_t> hidden_size{1, 10};
    // std::vector<size_t> input_size{10};
    std::vector<std::vector<std::string>> activations = {{"relu", "tanh"}, {"tanh", "sigmoid"}, {"sigmoid", "tanh"},
                                                         {"tanh", "relu"}};
    std::vector<bool> linear_before_reset = {true, false};
    std::vector<float> clip{0.f};
    std::vector<float> clip_non_zeros{0.7f};
    std::vector<std::vector<std::string>> activations_onednn = {{"sigmoid", "tanh"}};
    std::vector<bool> linear_before_reset_onednn = {true};
    std::vector<ov::op::RecurrentSequenceDirection> direction = {ov::op::RecurrentSequenceDirection::FORWARD,
                                                                 ov::op::RecurrentSequenceDirection::REVERSE};
    std::vector<ov::op::RecurrentSequenceDirection> direction_bi = {ov::op::RecurrentSequenceDirection::BIDIRECTIONAL};

    std::vector<ov::element::Type> netPrecisions = {ov::element::f32,
                                                    ov::element::f16};

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonZeroClip, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode),
                                    ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_zero_clip_static)),
                                    // ::testing::ValuesIn(input_size), // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset),
                                    ::testing::ValuesIn(direction),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonZeroClipBidirect, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode),
                                    ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_bidirect_zero_clip_static)),
                                    // ::testing::ValuesIn(input_size), // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset),
                                    ::testing::ValuesIn(direction_bi),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonClip, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode),
                                    ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_non_zero_clip_static)),
                                    // ::testing::ValuesIn(input_size),  // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations),
                                    ::testing::ValuesIn(clip_non_zeros),
                                    ::testing::ValuesIn(linear_before_reset),
                                    ::testing::ValuesIn(direction),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonClipBidirect, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode),
                                    ::testing::ValuesIn(ov::test::static_shapes_to_test_representation(input_shapes_bidirect_non_zero_clip_static)),
                                    // ::testing::ValuesIn(input_size),  // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations),
                                    ::testing::ValuesIn(clip_non_zeros),
                                    ::testing::ValuesIn(linear_before_reset),
                                    ::testing::ValuesIn(direction_bi),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonZeroClip_B1, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::Values(input_shapes_b1, input_shapes_b1_nontrivial),
                                    // ::testing::ValuesIn(input_size), // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceCommonZeroClipBidirect_B1, GRUSequenceTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::Values(input_shapes_bidirect_b1, input_shapes_bidirect_b1_nontrivial),
                                    // ::testing::ValuesIn(input_size), // hardcoded to 10 due to Combine supports up to 10 args
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction_bi),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

        INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceNoClip, GRUSequenceNoClipGPUTest,
                            ::testing::Combine(
                                    ::testing::Values(SequenceTestsMode::PURE_SEQ),
                                    ::testing::Values(ov::test::static_shapes_to_test_representation(
                                            input_shapes_zero_clip_static.front())),
                                    ::testing::Values(std::vector<std::string>{"sigmoid", "tanh"}),
                                    ::testing::Values(std::numeric_limits<float>::infinity(),
                                                      -1.f,
                                                      -std::numeric_limits<float>::infinity(),
                                                      std::numeric_limits<float>::quiet_NaN()),
                                    ::testing::Values(true),
                                    ::testing::Values(ov::op::RecurrentSequenceDirection::FORWARD),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::Values(ov::element::f32),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceUnsaturated, GRUSequenceUnsaturatedGPUTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::ValuesIn(input_shapes_unsaturated),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceUnsaturatedBidirect, GRUSequenceUnsaturatedGPUTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::ValuesIn(input_shapes_bidirect_unsaturated),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction_bi),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequencePaddedInput, GRUSequencePaddedInputGPUTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::ValuesIn(input_shapes_padded),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::Values(ov::op::RecurrentSequenceDirection::FORWARD),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceImported, GRUSequenceImportedGPUTest,
                            ::testing::Combine(
                                    ::testing::ValuesIn(mode_onednn),
                                    ::testing::Values(input_shapes_imported),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::Values(ov::op::RecurrentSequenceDirection::FORWARD),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

}  // namespace
