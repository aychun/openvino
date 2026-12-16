// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "impls/onednn/utils.hpp"
#include "gru_seq_inst.h"
#include "primitive_onednn_base.h"
#include "gru_seq_onednn.hpp"
#include "registry/implementation_map.hpp"

#include "kernel_selector_common.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <memory>
namespace cldnn::onednn {

struct gru_seq_onednn : typed_primitive_onednn_impl<gru_seq> {
    using parent = typed_primitive_onednn_impl<gru_seq>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::gru_seq_onednn)

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<gru_seq_onednn>(*this);
    }

    std::unordered_map<int, dnnl::memory> get_arguments(gru_seq_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;

        {
            int i = 0;
            auto& input = instance.input_memory(i);
            auto offset = get_layer_offset(instance.get_input_layout(i));
            auto mem = input.get_onednn_memory(_pd.dnnl::primitive_desc_base::src_desc(i), offset);
            args.insert({DNNL_ARG_SRC_LAYER, mem});
        }

        {
            int i = 1;
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i), _pd.dnnl::primitive_desc_base::src_desc(i));
            auto mem = input.get_onednn_memory(_pd.dnnl::primitive_desc_base::src_desc(i), offset);
            args.insert({DNNL_ARG_SRC_ITER, mem});
        }

        {
            int i = 2;
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i),
                                             _pd.dnnl::primitive_desc_base::weights_desc(0));
            auto mem = input.get_onednn_memory(_pd.dnnl::primitive_desc_base::weights_desc(0), offset);
            args.insert({DNNL_ARG_WEIGHTS_LAYER, mem});
        }

        {
            int i = 3;
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i),
                                             _pd.dnnl::primitive_desc_base::weights_desc(1));
            auto mem = input.get_onednn_memory(_pd.dnnl::primitive_desc_base::weights_desc(1), offset);
            args.insert({DNNL_ARG_WEIGHTS_ITER, mem});
        }

        {//bias
            int i = 4;
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i),
                                             _pd.dnnl::primitive_desc_base::weights_desc(2));
            auto mem = input.get_onednn_memory(_pd.dnnl::primitive_desc_base::weights_desc(2), offset);
            args.insert({DNNL_ARG_BIAS, mem});
        }

        {
            auto& output = instance.output_memory();
            auto offset = get_layer_offset(instance.get_output_layout());
            auto mem = output.get_onednn_memory(_pd.dnnl::primitive_desc_base::dst_desc(0), offset);
            args.insert({DNNL_ARG_DST_LAYER, mem});
        }

        {
            auto& output = instance.output_memory(1);
            auto offset = onednn::get_offset(instance.get_output_layout(1), _pd.dnnl::primitive_desc_base::dst_desc(1));
            auto mem = output.get_onednn_memory(_pd.dnnl::primitive_desc_base::dst_desc(1), offset);
            args.insert({DNNL_ARG_DST_ITER, mem});
        }

        return args;
    }

    static std::shared_ptr<WeightsReorderParams> get_weights_reorder(const kernel_impl_params& impl_params, const dnnl::primitive_desc& pd) {
        const auto weights_layout_idx = 2;
        auto source_weights_layout = impl_params.get_input_layout(weights_layout_idx);
        auto target_weights_layout = impl_params.get_input_layout(weights_layout_idx);
        auto W_desc = onednn::layout_to_memory_desc(source_weights_layout);
        auto grouped_weights = format::is_grouped(source_weights_layout.format);

        return std::make_shared<WeightsReorderParamsOneDNN>(source_weights_layout,
                                                            target_weights_layout,
                                                            W_desc,
                                                            W_desc,
                                                            false,
                                                            grouped_weights);
    }

    // Describes X [N, T, C] or Y [N, D, T, C] as the [T, N, D * C] that oneDNN expects. The strides come from the layout because
    // both batch-major and time-major formats reach this impl: query_formats() has no effect on dynamic nodes, which keep bfyx.
    static dnnl::memory::desc get_layer_memory_desc(const layout& l) {
        const auto shape = l.get_shape();
        const auto pitches = l.get_pitches();
        const auto time_axis = shape.size() - 2;
        const auto channel_axis = shape.size() - 1;
        const auto num_dir = shape.size() == 4 ? shape[1] : 1;
        OPENVINO_ASSERT(num_dir == 1 || l.format == format::ybfx,
                        "[GPU] Bidirectional onednn gru_seq supports only ybfx output, but got ",
                        l.to_short_string());
        const dnnl::memory::dims dims = {static_cast<dnnl::memory::dim>(shape[time_axis]),
                                         static_cast<dnnl::memory::dim>(shape[0]),
                                         static_cast<dnnl::memory::dim>(num_dir * shape[channel_axis])};
        const dnnl::memory::dims strides = {pitches[time_axis], pitches[0], pitches[channel_axis]};
        return {dims, onednn::convert_data_type(l.data_type), strides};
    }

    // Byte offset of the first element for get_layer_memory_desc(). onednn::get_offset() ignores padding along the channels, which
    // X has when an in-place crop of a dynamic shape produces it.
    static int64_t get_layer_offset(const layout& l) {
        return static_cast<int64_t>(l.get_linear_offset() * data_type_traits::size_of(l.data_type));
    }

    static std::shared_ptr<dnnl::lbr_gru_forward::primitive_desc> get_gru_primitive_descriptor(const kernel_impl_params& impl_params, cldnn::engine& engine,
                                                                                               const dnnl::primitive_attr& attr,
                                                                                               ov::op::RecurrentSequenceDirection direction) {
        auto prim = impl_params.typed_desc<gru_seq>();
        auto num_dir = static_cast<size_t>(prim->num_directions());
        assert(prim->linear_before_reset);
        const auto& src_shape = impl_params.get_input_layout(0).get_shape();
        auto input_md = get_layer_memory_desc(impl_params.get_input_layout(0));
        auto initial_hidden_shape_mod = impl_params.get_input_layout(1).get_shape();
        initial_hidden_shape_mod = { 1, num_dir, initial_hidden_shape_mod[0], initial_hidden_shape_mod[2] };
        auto initial_hidden =  onednn::layout_to_memory_desc(impl_params.get_input_layout(1).clone_with_other_shape(initial_hidden_shape_mod));
        auto W_shape_mod = ov::Shape{1, num_dir, src_shape[2], 3, initial_hidden_shape_mod[3]};
        auto w_layout = impl_params.get_input_layout(2).clone_with_other_shape(W_shape_mod);
        w_layout.format = cldnn::format::bfzyx;
        auto W_md = onednn::layout_to_memory_desc(w_layout);
        auto R_shape_mod = ov::Shape{1, num_dir, initial_hidden_shape_mod[3], 3, initial_hidden_shape_mod[3]};
        auto r_layout = impl_params.get_input_layout(3).clone_with_other_shape(R_shape_mod);
        r_layout.format = cldnn::format::bfzyx;
        auto R_md = onednn::layout_to_memory_desc(r_layout);
        auto B_shape_mod = impl_params.get_input_layout(4).get_shape();
        B_shape_mod = {1, num_dir, 4, B_shape_mod[1]/4};
        auto b_layout = impl_params.get_input_layout(4).clone_with_other_shape(B_shape_mod);
        b_layout.format = cldnn::format::bfyx;
        auto B_md = onednn::layout_to_memory_desc(b_layout);
        auto output_md = get_layer_memory_desc(impl_params.get_output_layout());
        auto output1_md = onednn::layout_to_memory_desc(impl_params.get_output_layout().clone_with_other_shape(initial_hidden_shape_mod));
        OPENVINO_ASSERT(input_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the input memory descriptor of onednn gru_seq cannot be 'any'.");
        OPENVINO_ASSERT(output_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the output memory descriptor of onednn gru_seq cannot be 'any'.");

        dnnl::memory::desc emptyMemDescriptor;
        dnnl::rnn_direction gru_desc_dir;
        if (direction == ov::op::RecurrentSequenceDirection::FORWARD) {
            gru_desc_dir = dnnl::rnn_direction::unidirectional_left2right;
        } else if (direction == ov::op::RecurrentSequenceDirection::REVERSE) {
            gru_desc_dir = dnnl::rnn_direction::unidirectional_right2left;
        } else {
            gru_desc_dir = dnnl::rnn_direction::bidirectional_concat;
        }
        auto eng = engine.get_onednn_engine();
        return std::make_shared<dnnl::lbr_gru_forward::primitive_desc>(
            eng,
            dnnl::prop_kind::forward_inference,
            gru_desc_dir,
            input_md,
            initial_hidden,
            W_md,
            R_md,
            B_md,
            output_md,
            output1_md);
    }

public:
void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
    parent::save(ob);
    const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ob.getKernelImplParams());
    auto prim = impl_params->typed_desc<gru_seq>();
    ob << prim->linear_before_reset;
    ob << static_cast<int>(prim->direction);
    ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::load(ib);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
        ov::op::RecurrentSequenceDirection direction;
        int dir;
        bool linear_before_reset;
        ib >> linear_before_reset;
        OPENVINO_ASSERT(linear_before_reset);
        ib >> dir;
        direction = static_cast<ov::op::RecurrentSequenceDirection>(dir);
        dnnl::rnn_direction gru_desc_dir;
        unsigned long num_dir = 1;
        if (direction == ov::op::RecurrentSequenceDirection::FORWARD) {
            gru_desc_dir = dnnl::rnn_direction::unidirectional_left2right;
        } else if (direction == ov::op::RecurrentSequenceDirection::REVERSE) {
            gru_desc_dir = dnnl::rnn_direction::unidirectional_right2left;
        } else {
            gru_desc_dir = dnnl::rnn_direction::bidirectional_concat;
            num_dir = 2;
        }
        const auto& src_shape = impl_params->get_input_layout(0).get_shape();
        auto input_md = get_layer_memory_desc(impl_params->get_input_layout(0));
        auto initial_hidden_shape_mod = impl_params->get_input_layout(1).get_shape();
        initial_hidden_shape_mod = {1, num_dir, initial_hidden_shape_mod[0], initial_hidden_shape_mod[2]};
        auto initial_hidden_md = onednn::layout_to_memory_desc(impl_params->get_input_layout(1).clone_with_other_shape(initial_hidden_shape_mod));
        auto W_shape_mod = ov::Shape{1, num_dir, src_shape[2], 3, initial_hidden_shape_mod[3]};
        auto w_layout = impl_params->get_input_layout(2).clone_with_other_shape(W_shape_mod);
        w_layout.format = cldnn::format::bfzyx;
        auto W_md = onednn::layout_to_memory_desc(w_layout);
        auto R_shape_mod = ov::Shape{1, num_dir, initial_hidden_shape_mod[3], 3, initial_hidden_shape_mod[3]};
        auto r_layout = impl_params->get_input_layout(3).clone_with_other_shape(R_shape_mod);
        r_layout.format = cldnn::format::bfzyx;
        auto R_md = onednn::layout_to_memory_desc(r_layout);
        auto B_shape_mod = impl_params->get_input_layout(4).get_shape();
        B_shape_mod = {1, num_dir, 4, B_shape_mod[1]/4};
        auto B_md = onednn::layout_to_memory_desc(impl_params->get_input_layout(4).clone_with_other_shape(B_shape_mod));
        auto output_md = get_layer_memory_desc(impl_params->get_output_layout());
        auto output1_md = onednn::layout_to_memory_desc(impl_params->get_output_layout(1).clone_with_other_shape(initial_hidden_shape_mod));

        auto prim_desc = std::make_shared<dnnl::lbr_gru_forward::primitive_desc>(
            ib.get_engine().get_onednn_engine(),
            dnnl::prop_kind::forward_inference,
            gru_desc_dir,
            input_md,
            initial_hidden_md,
            W_md,
            R_md,
            B_md,
            output_md,
            output1_md);
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;
        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    static std::unique_ptr<primitive_impl> create(const gru_seq_node& arg, const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;
        auto direction = arg.direction();
        auto prim_desc = get_gru_primitive_descriptor(impl_params, engine, *attr, direction);
        return std::make_unique<gru_seq_onednn>(engine, config, attr, *prim_desc, get_weights_reorder(impl_params, *prim_desc));
    }
};

std::unique_ptr<primitive_impl> GRUSeqImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const  {
    assert(node.is_type<gru_seq>());
    return onednn::gru_seq_onednn::create(static_cast<const gru_seq_node&>(node), params);
}

}  // namespace cldnn::onednn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::gru_seq_onednn)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::gru_seq)
