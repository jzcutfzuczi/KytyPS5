#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <compare>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);

	using ClearColors = std::array<vk::ClearColorValue, 8>;
	// Clears layers of the bound attachment to one of `colors` each, inside a rendering with that
	// attachment alone: `draws` holds `count` indirect draws of 3 vertices, whose first instance is
	// layer * 8 + color. The GPU steps over the empty ones, far cheaper than a conditional clear
	// of every layer and color.
	void ClearLayers(vk::CommandBuffer command, vk::Format format, uint32_t samples,
	                 const vk::Rect2D& area, const ClearColors& colors, vk::Buffer draws,
	                 uint32_t count);

private:
	struct PipelineKey {
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	// A triangle list with dynamic viewport and scissor, for one depth or color attachment.
	[[nodiscard]] vk::Pipeline CreatePipeline(PipelineKey key, vk::ShaderModule vertex,
	                                          vk::ShaderModule fragment, vk::PipelineLayout layout,
	                                          bool depth) const;
	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
	[[nodiscard]] vk::Pipeline GetClearPipeline(PipelineKey key);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	std::vector<Pipeline>   m_pipelines;
	vk::PipelineLayout      m_clear_layout = nullptr;
	std::vector<Pipeline>   m_clear_pipelines;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
