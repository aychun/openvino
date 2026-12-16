// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <vector>
#include "single_op_tests/gru_sequence.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"
#include "common_test_utils/test_enums.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gru_sequence.hpp"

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

    // GRUSequenceTest fills weights and inputs with whole numbers from 0 to 9. They saturate the gates, so the output is the
    // same even if batch and sequence are mixed up. Values in [-1, 1) show the difference.
    class GRUSequenceBatchGPUTest : public GRUSequenceTest {
    protected:
        void SetUp() override {
            GRUSequenceTest::SetUp();
            for (const auto& op : function->get_ops()) {
                if (!ov::is_type<ov::op::v5::GRUSequence>(op)) {
                    continue;
                }
                for (size_t port = 3; port < 6; ++port) {  // W, R, B
                    const auto tensor = make_small_values(op->get_input_element_type(port), op->get_input_shape(port), port);
                    op->input(port).replace_source_output(std::make_shared<ov::op::v0::Constant>(tensor));
                }
            }
        }

        void generate_inputs(const std::vector<ov::Shape>& shapes) override {
            inputs.clear();
            for (size_t i = 0; i < function->inputs().size(); ++i) {
                const auto& input = function->input(i);
                inputs.insert({input.get_node_shared_ptr(), make_small_values(input.get_element_type(), shapes[i], i)});
            }
        }

    private:
        static ov::Tensor make_small_values(const ov::element::Type& type, const ov::Shape& shape, size_t seed) {
            return ov::test::utils::create_and_fill_tensor(type,
                                                           shape,
                                                           ov::test::utils::InputGenerateData(-1, 2, 1000, static_cast<int32_t>(seed + 1)));
        }
    };

    TEST_P(GRUSequenceBatchGPUTest, Inference) {
        run();
        const bool is_bidirectional = std::get<5>(GetParam()) == ov::op::RecurrentSequenceDirection::BIDIRECTIONAL;
        ov::test::CheckNumberOfNodesWithType(compiledModel, "GRU_Seq", is_bidirectional ? 2 : 1);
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

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceBatch, GRUSequenceBatchGPUTest,
                            ::testing::Combine(
                                    ::testing::Values(SequenceTestsMode::PURE_SEQ),
                                    ::testing::Values(ov::test::static_shapes_to_test_representation(std::vector<ov::Shape>{{3, 5, 4}, {3, 1, 6}, {3}})),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

    INSTANTIATE_TEST_SUITE_P(smoke_GRUSequenceBatchBidirect, GRUSequenceBatchGPUTest,
                            ::testing::Combine(
                                    ::testing::Values(SequenceTestsMode::PURE_SEQ),
                                    ::testing::Values(ov::test::static_shapes_to_test_representation(std::vector<ov::Shape>{{3, 5, 4}, {3, 2, 6}, {3}})),
                                    ::testing::ValuesIn(activations_onednn),
                                    ::testing::ValuesIn(clip),
                                    ::testing::ValuesIn(linear_before_reset_onednn),
                                    ::testing::ValuesIn(direction_bi),
                                    ::testing::Values(InputLayerType::CONSTANT),
                                    ::testing::ValuesIn(netPrecisions),
                                    ::testing::Values(ov::test::utils::DEVICE_GPU)),
                            GRUSequenceTest::getTestCaseName);

}  // namespace
