// Modified version of RELAX denoiser from NVIDIA NRD

#include "headers/Camera.hlsl"
#include "headers/GeometryBuffers.hlsl"
#include "headers/Random.hlsl"
#include "headers/MathConstants.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Math.hlsl"
#include "resources/CommonSamplerResources.hlsl"

struct DenoiseDiffuseDirectLightingUB {
	uint  Reset;
	uint  FrameIndex;
	uint  MaxHistoryLength;
	uint  MaxFastHistoryLength;
	float DepthHistoryThreshold;
	float DilatedConvolutionLuminanceSize;
	float ConvolutionNormalDifferenceWeight;
	uint  DenoiseDiffuseIndirect;
	uint  MaxIndirectHistoryLength;
	uint  AntiLagEnable;
	float AntiLagSigma;
	float AntiLagMinRelative;
	float AntiLagQuietSigma;
	float AntiLagHoldFrames;
	float Padding0;
	float Padding1;
};

ConstantBuffer<DenoiseDiffuseDirectLightingUB> UB;

// The alpha of the denoised diffuse indirect texture stores (history length + INDIRECT_FOLLOWING_FLAG * following) / 255.
// While the slow history follows the fast one, the length counts the quiet frames of the fast history.
#define INDIRECT_FOLLOWING_FLAG 64.0f
// Length of the exponential average that estimates the variance of the input of the fast history.
#define ANTI_LAG_VARIANCE_HISTORY_LENGTH 32.0f
// A frame whose innovation exceeds this many standard deviations of that estimate does not update it.
#define ANTI_LAG_CLIP_SIGMA 4.0f

// A float32 value stored into an rgba16f image is truncated, not rounded (f32tof16 is as well). An average
// that is stored every frame loses half a unit in the last place each time and settles below its input, so
// half a unit is added before it is stored.
float RoundToFP16 (float Value) {
	// Half a unit in the last place, from the exponent. Below the normal range of float16 it is half the
	// spacing of the subnormal numbers.
	float HalfUnit = asfloat(max(asuint(Value) & 0x7F800000, 113u << 23) - (11u << 23));
	return min(Value + HalfUnit, FP16_MAX);
}
float3 RoundToFP16 (float3 Value) {
	return float3(RoundToFP16(Value.x), RoundToFP16(Value.y), RoundToFP16(Value.z));
}

// Acos(x) (approximate)
// https://www.desmos.com/calculator/x6ut8ros1u
#define AcosApprox( x ) ( sqrt( 2.0f ) * sqrt( saturate( 1.0f - x ) ) )

// Similar to Lumen
float GetFilterPositionWeight(float NeighborLinearDepth, float LinearDepth, float Factor = 2000.f)
{
	float DepthDifference = abs(NeighborLinearDepth - LinearDepth);
	float RelativeDepthDifference = DepthDifference / LinearDepth;
	return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

float GetPlaneDistanceWeight(float3 WorldPosition, float3 CenterWorldPosition, float3 Normal, float RefLinearDepth, float Factor = 2000.f) {
	float Distance = dot(WorldPosition - CenterWorldPosition, Normal);
	float RelativeDepthDifference = Distance / RefLinearDepth;
	return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

float GetDepthWeight (float Depth1, float Depth2, float Factor = 2000.f) {
	float Distance = abs(Depth1 - Depth2);
	float RelativeDepthDifference = Distance / max(min(Depth1, Depth2), 1e-5f);
	return exp2(-Factor * (RelativeDepthDifference * RelativeDepthDifference));
}

float NormalWeight (float3 NormalA, float3 NormalB, float Relaxtion = 0) {
	float Theta = AcosApprox(saturate(dot(NormalA, NormalB)));
	return exp2(- (1.5 - saturate(Relaxtion)) * Theta * UB.ConvolutionNormalDifferenceWeight);
}

float GaussianWeight (float r) { // Assume sigma = 1
	return exp( -0.66 * r * r );
}

static const float3 POISSON_8[8] =
{
    float3( -0.4706069, -0.4427112, +0.6461146 ),
    float3( -0.9057375, +0.3003471, +0.9542373 ),
    float3( -0.3487388, +0.4037880, +0.5335386 ),
    float3( +0.1023042, +0.6439373, +0.6520134 ),
    float3( +0.5699277, +0.3513750, +0.6695386 ),
    float3( +0.2939128, -0.1131226, +0.3149309 ),
    float3( +0.7836658, -0.4208784, +0.8895339 ),
    float3( +0.1564120, -0.8198990, +0.8346850 )
};

bool IsOutOfFilm(int2 PixelCoords) {
	CameraParameters C = GetActiveCamera();
	return any(PixelCoords < 0) || any(PixelCoords >= C.FilmDimensions);
}

bool IsOutOfFilm(float2 PixelFilmPosition) {
	CameraParameters C = GetActiveCamera();
	return any(PixelFilmPosition < 0) || any(PixelFilmPosition >= C.FilmDimensions);
}

Texture2D<float4> G_Normal;
Texture2D<float> G_Depth;

Texture2D<float>  PreviousDepthTexture;

SamplerState PointBorder0Sampler;

Texture2D<float4> InputDiffuseDirectRadianceTexture;
Texture2D<float4> InputDiffuseIndirectRadianceTexture;
Texture2D<float> PreviousHistoryLengthTexture;

[[vk::image_format("r8")]]
RWTexture2D<float> RWHistoryLengthTexture;

Texture2D<float4> PreviousPreFilteredDiffuseDirectRadianceTexture;
Texture2D<float4> PreviousDenoisedDiffuseIndirectRadianceTexture; // rgb = radiance, a = history length (+ following flag) / 255
// rgb = radiance, a = variance of the luminance of its input
Texture2D<float4> PreviousFastDiffuseIndirectTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWPreFilteredDiffuseDirectRadianceTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDenoisedDiffuseDirectRadianceTexture;


[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDenoisedDiffuseIndirectRadianceTexture;
// rgb = radiance, a = variance of the luminance of its input
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWFastDiffuseIndirectTexture;

#define ANTILAG_ACCELERATION_AMOUNT_SCALE 0.4f

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

// Keep how many current frame pixels reprojected to the same previous frame pixel
RWTexture2D<uint> RWPreviousFrameShareCountTexture;
// Keep the minimum depth among the current frame pixels reprojected to the same previous frame pixel
// That pixel with minimum depth is most likely to be the reasonable predecessor for the previous frame pixel
RWTexture2D<uint> RWPreviousFrameShareMinDepthTexture;

uint PackShareMinDepthRecord (float Depth, uint PixelMark) {
	uint DepthAsUint = asuint(Depth);
	return (DepthAsUint & 0xffffffc0u) | ((PixelMark & 0x3fu));
}
uint UnpackPixelMarkFromShareMinDepthRecord (uint Record) {
	return Record & 0x3fu;
}

uint GetPixelMark (uint2 Pixel) {
	return (Pixel.x & 0xfu) ^ ((Pixel.y & 0xfu) << 2);
}

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void ClearPreviousFrameShareTextures (uint2 DispatchID : SV_DispatchThreadID) {
	CameraParameters C = GetActiveCamera();
	if(IsOutOfFilm(DispatchID)) return; // Out of film
	RWPreviousFrameShareCountTexture[DispatchID] = 0;
	RWPreviousFrameShareMinDepthTexture[DispatchID] = PackShareMinDepthRecord(FLT_MAX, 0);
}

float GetGaussianDistributionSimilarityWeight (float mu1, float sigma1, float mu2, float sigma2) {
	// Bhattacharyya distance
	float s2 = max(sigma1 * sigma1 + sigma2 * sigma2, 1e-6f);
	return sqrt(2 * sigma1 * sigma2 / s2) * exp( - Squared(mu1 - mu2) / (4 * s2) );
}

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void PreFilterDiffuseLightingAndTemporalAccumulate (uint2 DispatchID : SV_DispatchThreadID) {
	CameraParameters C = GetActiveCamera();
	CameraParameters PrevC = GetPreviousCamera();
	if(IsOutOfFilm(DispatchID)) return; // Out of film
	uint2 CenterPixelCoords = int2(DispatchID);
	float2 CenterFilmPosition = float2(CenterPixelCoords) + 0.5f;
	float2 CenterUV = CenterFilmPosition * C.InvFilmDimensions;
	float  CenterReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, CenterUV, 0).r;
	float  ToLinear = 1.f / length(NDC2ToCameraDirectionUnnormalized(C, UVToNDC2(CenterUV)));
	bool bSurface = true;
	if(CenterReversedZDepth == 0) {
		bSurface = false;
		RWPreFilteredDiffuseDirectRadianceTexture[CenterPixelCoords] = 0.f.xxxx;
		RWDenoisedDiffuseIndirectRadianceTexture[CenterPixelCoords] = 0.f.xxxx;
		RWFastDiffuseIndirectTexture[CenterPixelCoords] = 0.f.xxxx;
		RWHistoryLengthTexture[CenterPixelCoords] = 0;
	}
	if(!bSurface) {
		// No lighting in this pixel. Stop processing.
		return ;
	}

	// Prefilter input diffuse lighting
	float KernelRadius = 2.8;
	float3 CenterNormal = normalize(2.f * G_Normal.SampleLevel(PointEdgeSampler, CenterUV, 0).xyz - 1.f);
	float  CenterLinearDepth = ReversedZDepthToLinearDepth(C, CenterReversedZDepth);
	float3 CenterWorldPosition = RecoverWorldPositionNDC2(C, UVToNDC2(CenterUV), CenterLinearDepth);
	float3 SumDiffuseDirectRadiance = 0;
	float3 SumDiffuseDirectRadiance2 = 0;
	float3 SumDiffuseIndirectRadiance = 0;
	float SumDiffusePreFilterWeight = 0;

	for(int SampleIndex = 0; SampleIndex < 8; SampleIndex++) {
		float3 PoissionSample = POISSON_8[SampleIndex];
		float RotationAngle = InterleavedGradientNoise(3761.f.xx + CenterFilmPosition, UB.FrameIndex) * (2 * PI);
		PoissionSample.xy = RotateVector2D(PoissionSample.xy, RotationAngle);
		float2 FilmOffset = PoissionSample.xy * KernelRadius;
		float2 SampleFilmPosition = CenterFilmPosition + FilmOffset;
		float2 SampleUV = SampleFilmPosition * C.InvFilmDimensions;
		float SampleToLinear = 1.f / length(NDC2ToCameraDirectionUnnormalized(C, UVToNDC2(SampleUV)));
		// Mesh Diffuse
		if(bSurface) {
			float SampleReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, SampleUV, 0).r;
			float3 SampleNormal = normalize(2.f * G_Normal.SampleLevel(PointEdgeSampler, SampleUV, 0).xyz - 1.f);
			float3 SampleDiffuseDirectRadiance = InputDiffuseDirectRadianceTexture.SampleLevel(PointEdgeSampler, SampleUV, 0).rgb;
			float3 SampleDiffuseIndirectRadiance = InputDiffuseIndirectRadianceTexture.SampleLevel(PointEdgeSampler, SampleUV, 0).rgb;
			float SampleLinearDepth = ReversedZDepthToLinearDepth(C, SampleReversedZDepth);
			float3 SampleWorldPosition = RecoverWorldPositionNDC2(C, UVToNDC2(SampleUV), SampleLinearDepth);
			float Weight = GetPlaneDistanceWeight(SampleWorldPosition, CenterWorldPosition, CenterNormal, CenterLinearDepth);
			Weight *= NormalWeight(CenterNormal, SampleNormal, 1);
			Weight *= GaussianWeight(PoissionSample.z);
			if(IsOutOfFilm(SampleFilmPosition) || SampleReversedZDepth == 0) { // Empty pixel
				Weight *= 0;
			}
			SumDiffuseDirectRadiance   += SampleDiffuseDirectRadiance   * Weight;
			SumDiffuseDirectRadiance2  += SampleDiffuseDirectRadiance * SampleDiffuseDirectRadiance * Weight;
			SumDiffuseIndirectRadiance += SampleDiffuseIndirectRadiance * Weight;
			SumDiffusePreFilterWeight  += Weight;
		}
	}
	float3 NewDiffuseDirectRadiance = SumDiffuseDirectRadiance / max(SumDiffusePreFilterWeight, 1e-5f);
	float3 NewDiffuseIndirectRadiance = SumDiffuseIndirectRadiance / max(SumDiffusePreFilterWeight, 1e-5f);
	float  NewDiffuseIndirectLuminance = RadianceToLuminance(NewDiffuseIndirectRadiance);
	float  NewDiffuseDirectLuminance = RadianceToLuminance(NewDiffuseDirectRadiance);
	float4 NewDiffuseDirectRadianceVariance = float4(NewDiffuseDirectRadiance, NewDiffuseDirectLuminance * NewDiffuseDirectLuminance);
	
	// Fetch history data
	float4 OldDiffuseDirectRadianceVariance = 0;
	float4 OldDiffuseIndirectRadianceVariance = 0;
	float OldHistoryLength = 0;
	float OldDiffuseIndirectHistoryLength = 0;
	bool  OldDiffuseIndirectFollowing = false;
	// rgb = radiance, a = variance of the luminance of its input
	float4 OldFastDiffuseIndirect = 0;
	// Reproject from previous frame to get history information
	if(bSurface) {
		float3 CenterNDC = float3(UVToNDC2(CenterUV), 1 - CenterReversedZDepth);
		float3 PreviousNDC  = ReprojectToPreviousNDCFromNDC(C, CenterNDC);
		float3 ViewDirection = -NDC2ToCameraDirection(C, CenterNDC.xy);
		// TODO: the normal should be a low frequency one.
		float3 Normal = normalize(2.f * G_Normal.SampleLevel(PointEdgeSampler, CenterUV, 0).xyz - 1.f);
		
		if(all(PreviousNDC.xy >= -1) && all(PreviousNDC.xy <= 1)) {
			float2 PreviousScreenPosition = NDC2ToScreenPosition(PrevC, PreviousNDC.xy);
			// Make sure the billinear weights are consistent with gathered texels
			float2 HistoryBillinearPos = PreviousScreenPosition - 0.5f;
			float2 HistoryBillinearSubPixel = frac(HistoryBillinearPos);
			float2 HistoryBillinearPixel = floor(HistoryBillinearPos);
			// Use previous camera film dimensions for previous frame gather
			float2 HistoryGatherUV = (HistoryBillinearPixel + 1.f) * PrevC.InvFilmDimensions;
			float4 HistoryZDepths = 1 - PreviousDepthTexture.GatherRed(PointBorder0Sampler, HistoryGatherUV).wzxy;
			float  PrevLinearDepth = ZDepthToLinearDepth(PrevC, PreviousNDC.z);
			float4 HistoryLinearDepths = float4(
				ZDepthToLinearDepth(C, HistoryZDepths.x),
				ZDepthToLinearDepth(C, HistoryZDepths.y),
				ZDepthToLinearDepth(C, HistoryZDepths.z),
				ZDepthToLinearDepth(C, HistoryZDepths.w)
			);
			float4 DepthDistances = abs(HistoryLinearDepths - PrevLinearDepth);
			float  Noise = InterleavedGradientNoise(CenterFilmPosition, UB.FrameIndex);
			float4 BaseThresholds = UB.DepthHistoryThreshold * lerp(0.5, 1.5, Noise);
			// UE's solution to false-positive disocclusions on smooth geometry edges
			// (applies to the raw depth test only, see below)
			float4 DepthThresholds = BaseThresholds / clamp(saturate(dot(ViewDirection, Normal)), .1f, 1.0f);
			// Disocclusion test = raw depth test OR planar-predicted depth test.
			const float2 TapOffsets[4] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 1) };
			float4 OcclusionWeights;
			[unroll]
			for (uint TapIndex = 0; TapIndex < 4; TapIndex++) {
				// Raw depth test, identical to the original: covers taps whose G-buffer
				// normal is unreliable.
				bool bAccept = DepthDistances[TapIndex] < PrevLinearDepth * DepthThresholds[TapIndex];
				float2 TapUV = (HistoryBillinearPixel + TapOffsets[TapIndex] + 0.5f) * PrevC.InvFilmDimensions;
				float3 TapWorldPosition = RecoverWorldPositionNDC2(PrevC, UVToNDC2(TapUV), HistoryLinearDepths[TapIndex]);
				float3 TapRay = TapWorldPosition - PrevC.Position;
				float  TapRayDotN = dot(TapRay, Normal);
				if (abs(TapRayDotN) > 1e-6f) {
					float PlaneT = dot(CenterWorldPosition - PrevC.Position, Normal) / TapRayDotN;
					// 4x base threshold absorbs G-buffer normal quantization, which tilts
					// the predicted plane and inflates the error at steep depth gradients.
					bAccept = bAccept || abs(PlaneT - 1.0f) < 4.0f * BaseThresholds[TapIndex];
				}
				OcclusionWeights[TapIndex] = bAccept ? 1 : 0;
			}
			float4 BillinearWeights = float4(
				(1.f - HistoryBillinearSubPixel.x) * (1.f - HistoryBillinearSubPixel.y),
				HistoryBillinearSubPixel.x * (1.f - HistoryBillinearSubPixel.y),
				(1.f - HistoryBillinearSubPixel.x) * HistoryBillinearSubPixel.y,
				HistoryBillinearSubPixel.x * HistoryBillinearSubPixel.y
			);
			float4 Weights = OcclusionWeights * BillinearWeights;
			Weights = Weights / max(dot(Weights, 1), 1e-6f);

			Texture2D<float4> HistoryDD = PreviousPreFilteredDiffuseDirectRadianceTexture;
			{
				int2 BasePixel = HistoryBillinearPixel;
				int2 P00 = clamp(BasePixel, int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P10 = clamp(BasePixel + int2(1, 0), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P01 = clamp(BasePixel + int2(0, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P11 = clamp(BasePixel + int2(1, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				float4 R00 = HistoryDD.Load(int3(P00, 0));
				float4 R10 = HistoryDD.Load(int3(P10, 0));
				float4 R01 = HistoryDD.Load(int3(P01, 0));
				float4 R11 = HistoryDD.Load(int3(P11, 0));
				OldDiffuseDirectRadianceVariance = R00 * Weights.x + R10 * Weights.y + R01 * Weights.z + R11 * Weights.w;
			}
			Texture2D<float4> HistoryDI = PreviousDenoisedDiffuseIndirectRadianceTexture;
			{
				int2 BasePixel = HistoryBillinearPixel;
				int2 P00 = clamp(BasePixel, int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P10 = clamp(BasePixel + int2(1, 0), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P01 = clamp(BasePixel + int2(0, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P11 = clamp(BasePixel + int2(1, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				float4 R00 = HistoryDI.Load(int3(P00, 0));
				float4 R10 = HistoryDI.Load(int3(P10, 0));
				float4 R01 = HistoryDI.Load(int3(P01, 0));
				float4 R11 = HistoryDI.Load(int3(P11, 0));
				OldDiffuseIndirectRadianceVariance = R00 * Weights.x + R10 * Weights.y + R01 * Weights.z + R11 * Weights.w;
				// The state is decoded per tap: averaging a flagged and an unflagged state would turn the flag into length.
				float4 States = round(float4(R00.a, R10.a, R01.a, R11.a) * 255.f);
				float4 TapLengths = States - INDIRECT_FOLLOWING_FLAG * step(INDIRECT_FOLLOWING_FLAG, States);
				OldDiffuseIndirectHistoryLength = dot(TapLengths, Weights);
				OldDiffuseIndirectFollowing = dot(step(INDIRECT_FOLLOWING_FLAG, States), Weights) >= 0.5f;
			}
			Texture2D<float4> HistoryFast = PreviousFastDiffuseIndirectTexture;
			{
				int2 BasePixel = HistoryBillinearPixel;
				int2 P00 = clamp(BasePixel, int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P10 = clamp(BasePixel + int2(1, 0), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P01 = clamp(BasePixel + int2(0, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P11 = clamp(BasePixel + int2(1, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				float4 F00 = HistoryFast.Load(int3(P00, 0));
				float4 F10 = HistoryFast.Load(int3(P10, 0));
				float4 F01 = HistoryFast.Load(int3(P01, 0));
				float4 F11 = HistoryFast.Load(int3(P11, 0));
				OldFastDiffuseIndirect = F00 * Weights.x + F10 * Weights.y + F01 * Weights.z + F11 * Weights.w;
			}
			Texture2D<float> HistoryLength = PreviousHistoryLengthTexture;
			{
				int2 BasePixel = HistoryBillinearPixel;
				int2 P00 = clamp(BasePixel, int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P10 = clamp(BasePixel + int2(1, 0), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P01 = clamp(BasePixel + int2(0, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				int2 P11 = clamp(BasePixel + int2(1, 1), int2(0, 0), int2(C.FilmDimensions - 1));
				float R00 = HistoryLength.Load(int3(P00, 0)).r;
				float R10 = HistoryLength.Load(int3(P10, 0)).r;
				float R01 = HistoryLength.Load(int3(P01, 0)).r;
				float R11 = HistoryLength.Load(int3(P11, 0)).r;
				OldHistoryLength = dot(float4(R00, R10, R01, R11), Weights) * 255.f;
			}
		}
	}


	float NewHistoryLength = min(OldHistoryLength + 1, UB.MaxHistoryLength);

	// Diffuse indirect lighting also keeps a fast history of the same samples. Where the two histories
	// disagree by more than their noise explains, the slow one follows the fast one until the fast one
	// has been quiet for AntiLagHoldFrames frames.
	float OldIndirectHistoryLength = min(OldDiffuseIndirectHistoryLength, UB.MaxIndirectHistoryLength);
	float NewIndirectHistoryLength = min(OldIndirectHistoryLength + 1, UB.MaxIndirectHistoryLength);
	float FastHistoryLength = min(min(OldHistoryLength + 1, UB.MaxFastHistoryLength), NewIndirectHistoryLength);
	float OldFastHistoryLength = min(min(OldHistoryLength, UB.MaxFastHistoryLength), OldIndirectHistoryLength);

	float OldFastLuminance = RadianceToLuminance(OldFastDiffuseIndirect.rgb);
	// The fast history of this frame: its change decides whether the input is quiet.
	float3 FastDiffuseIndirect = lerp(OldFastDiffuseIndirect.rgb, NewDiffuseIndirectRadiance, 1 / max(FastHistoryLength, 1));
	float  FastLuminance = RadianceToLuminance(FastDiffuseIndirect);
	// The variance of the input is kept, not its second moment: in fp16 the second moment minus the squared
	// mean loses a variance this small to rounding.
	float FastLuminanceVariance = max(OldFastDiffuseIndirect.a, 0);
	// The floor keeps the estimate from rejecting every innovation while it starts from zero.
	float FlooredVariance = max(FastLuminanceVariance, Squared(UB.AntiLagMinRelative * OldFastLuminance));
	{
		float Innovation = Squared(NewDiffuseIndirectLuminance - FastLuminance);
		// A step of the lighting gives innovations far above the estimate. They do not update it: the threshold
		// of the anti-lag must not rise with the step it has to detect.
		if(Innovation <= Squared(ANTI_LAG_CLIP_SIGMA) * FlooredVariance) {
			FastLuminanceVariance = lerp(FastLuminanceVariance, Innovation, 1 / min(OldHistoryLength + 1, ANTI_LAG_VARIANCE_HISTORY_LENGTH));
		}
	}

	// Whether the slow history follows the fast one in this frame, and whether it still does in the next one.
	bool bFollow = false;
	bool bFollowing = false;
	float IndirectHistoryLength = NewIndirectHistoryLength;
	float NewStateLength = NewIndirectHistoryLength;
	if(UB.AntiLagEnable != 0 && UB.DenoiseDiffuseIndirect != 0 && UB.Reset == 0) {
		// Noise left in an exponential average of length N: variance * (1/N) / (2 - 1/N). The two averages share
		// their samples, so the noise of their difference also needs their covariance.
		float SlowAlpha = 1 / max(OldIndirectHistoryLength, 1);
		float FastAlpha = 1 / max(OldFastHistoryLength, 1);
		float SlowVariance = FlooredVariance * SlowAlpha / (2 - SlowAlpha);
		float FastVariance = FlooredVariance * FastAlpha / (2 - FastAlpha);
		float Covariance = FlooredVariance * SlowAlpha * FastAlpha / max(SlowAlpha + FastAlpha - SlowAlpha * FastAlpha, 1e-6f);
		float DifferenceSigma = sqrt(max(SlowVariance + FastVariance - 2 * Covariance, 0));
		float Difference = abs(RadianceToLuminance(OldDiffuseIndirectRadianceVariance.rgb) - OldFastLuminance);
		float Threshold = UB.AntiLagSigma * DifferenceSigma + UB.AntiLagMinRelative * OldFastLuminance;
		// A young slow history is short already, it does not need to follow.
		bFollow = OldDiffuseIndirectFollowing || (Difference > Threshold && OldIndirectHistoryLength > OldFastHistoryLength);
		if(bFollow) {
			bool bQuiet = abs(FastLuminance - OldFastLuminance) < UB.AntiLagQuietSigma * sqrt(FlooredVariance) / max(FastHistoryLength, 1);
			// While following, the stored length counts the quiet frames of the fast history, and a frame that
			// is not quiet counts one against them. The slow history runs with the length of the fast one until
			// the count is full.
			float QuietFrames = OldDiffuseIndirectFollowing
				? clamp(OldIndirectHistoryLength + (bQuiet ? 1 : -1), FastHistoryLength, FastHistoryLength + UB.AntiLagHoldFrames)
				: FastHistoryLength;
			bFollowing = QuietFrames < FastHistoryLength + UB.AntiLagHoldFrames;
			IndirectHistoryLength = FastHistoryLength;
			NewStateLength = bFollowing ? QuietFrames : FastHistoryLength + UB.AntiLagHoldFrames;
		}
	}
	float3 IndirectHistory = bFollow ? OldFastDiffuseIndirect.rgb : OldDiffuseIndirectRadianceVariance.rgb;


	float OutAlpha = 1 / NewHistoryLength;
// 	float OutFastAlpha = 1 / max(NewFastHistoryLength, 1);

	// Update fast history
	// float3 OldFastRadiance = RWPreFilteredFastRadianceTexture[CenterPixelCoords].xyz;
	// float3 OutFastRadiance = lerp(OldFastRadiance, NewDiffuseDirectRadianceVariance.rgb, OutFastAlpha);

	// Variance-clip the DIRECT lighting history against the spatial envelope of
	// the 8 prefilter samples.
	// 26.8.10 TODO this cause severe flickering with static geometry (room scene). Disabled.
	if(false) {
		float3 MeanDD = NewDiffuseDirectRadianceVariance.rgb;
		float3 MomentDD = SumDiffuseDirectRadiance2 / max(SumDiffusePreFilterWeight, 1e-5f);
		float3 SigmaDD = sqrt(max(MomentDD - MeanDD * MeanDD, 0));
		const float ClipGamma = 2.0f;
		float3 ClipMin = MeanDD - ClipGamma * SigmaDD;
		float3 ClipMax = MeanDD + ClipGamma * SigmaDD;
		OldDiffuseDirectRadianceVariance.rgb = clamp(OldDiffuseDirectRadianceVariance.rgb, ClipMin, ClipMax);
	}

	// Update history
	float4 OutDiffuseDirectRadianceVariance = float4(
		lerp(OldDiffuseDirectRadianceVariance.rgb, NewDiffuseDirectRadianceVariance.rgb, OutAlpha),
		NewDiffuseDirectRadianceVariance.a // Use newest filtered luminance variance (no blending)
	);
	OutDiffuseDirectRadianceVariance = clamp(OutDiffuseDirectRadianceVariance, 0, FP16_MAX);
	float4 OutDiffuseIndirectRadianceVariance = float4(
		lerp(IndirectHistory, NewDiffuseIndirectRadiance, 1 / IndirectHistoryLength),
		(NewStateLength + INDIRECT_FOLLOWING_FLAG * bFollowing) / 255.f
	);
	OutDiffuseIndirectRadianceVariance = clamp(OutDiffuseIndirectRadianceVariance, 0, FP16_MAX);
	
	// Reset history if requested
	if(UB.Reset == 1) {
		OutDiffuseDirectRadianceVariance = NewDiffuseDirectRadianceVariance;
		OutDiffuseIndirectRadianceVariance = float4(NewDiffuseIndirectRadiance, bSurface / 255.f);
		NewHistoryLength = bSurface;
		FastDiffuseIndirect = NewDiffuseIndirectRadiance;
		FastLuminanceVariance = 0;
	}

	// The direct lighting has no history acceleration.

	// Write out
    if(bSurface) {
        RWPreFilteredDiffuseDirectRadianceTexture[CenterPixelCoords] = OutDiffuseDirectRadianceVariance;
#ifdef OUTPUT_DIRECTLY
        RWDenoisedDiffuseDirectRadianceTexture[CenterPixelCoords] = float4(OutDiffuseDirectRadianceVariance.rgb, NewHistoryLength);
#endif
        if(UB.DenoiseDiffuseIndirect) {
            RWDenoisedDiffuseIndirectRadianceTexture[CenterPixelCoords] = float4(RoundToFP16(OutDiffuseIndirectRadianceVariance.rgb), OutDiffuseIndirectRadianceVariance.a);
        } else {
            float3 OriginalDiffuseIndirect = InputDiffuseIndirectRadianceTexture.SampleLevel(PointEdgeSampler, CenterUV, 0).rgb;
            RWDenoisedDiffuseIndirectRadianceTexture[CenterPixelCoords] = float4(OriginalDiffuseIndirect, OutDiffuseIndirectRadianceVariance.a);
        }
        RWHistoryLengthTexture[CenterPixelCoords] = NewHistoryLength / 255.f;
        RWFastDiffuseIndirectTexture[CenterPixelCoords] = float4(RoundToFP16(FastDiffuseIndirect), RoundToFP16(FastLuminanceVariance));
    }
}


float GetNormalWeightRelaxation (float Fraction) {
	return saturate(Fraction * Fraction);
}

Texture2D<float> HistoryLengthTexture;
Texture2D<float4> DilatedFilterInputDiffuseDirectRadianceTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDilatedFilterOutputFilteredDiffuseDirectRadiance;

#ifndef DILATED_FILTER_PASS
#define DILATED_FILTER_PASS 0
#endif

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void DilatedFilterDiffuseDirectLighting (uint2 DispatchID : SV_DispatchThreadID) {
	CameraParameters C = GetActiveCamera();
	if(IsOutOfFilm(DispatchID)) return; // Out of film
	uint2 CenterPixelCoords = DispatchID;
	float2 CenterFilmPosition = float2(CenterPixelCoords) + 0.5f;
	float2 CenterUV = CenterFilmPosition * C.InvFilmDimensions;
	float CenterReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, CenterUV, 0).r;
	float ToLinear = 1.f / length(NDC2ToCameraDirectionUnnormalized(C, UVToNDC2(CenterUV)));
	bool bSurface = CenterReversedZDepth != 0;
	if(!bSurface) {
		// Empty pixel
		RWDilatedFilterOutputFilteredDiffuseDirectRadiance[CenterPixelCoords] = float4(0, 0, 0, 0);
	}
	// Early out if the pixel is empty
	[branch]
	if(!bSurface) {
		return ;
	}

	float DilatedStepSize = 1 << (DILATED_FILTER_PASS + 1);

    static const float KernelWeightGaussian3x3[2] = { 0.44198, 0.27901 };

	float  HistoryLength = HistoryLengthTexture.SampleLevel(PointEdgeSampler, CenterUV, 0).r * 255;
	
	float3 CenterNormal = normalize(2.f * G_Normal.SampleLevel(PointEdgeSampler, CenterUV, 0).xyz - 1.f);
	float  CenterLinearDepth = ReversedZDepthToLinearDepth(C, CenterReversedZDepth);
	float3 CenterWorldPosition = RecoverWorldPositionNDC2(C, UVToNDC2(CenterUV), CenterLinearDepth);
	
	float4 CenterRadianceVariance = DilatedFilterInputDiffuseDirectRadianceTexture.SampleLevel(PointEdgeSampler, CenterUV, 0);

    // Diffuse normal weight is used for diffuse and can be used for specular depending on settings.
    // Weight strictness is higher as the Atrous step size increases.
    float PixelLobeAngleFraction = 1.f / sqrt(DilatedStepSize);
	// Relax lobe normal requirements for low history pixels for fast converngence
    PixelLobeAngleFraction = lerp(0.99, PixelLobeAngleFraction, saturate(HistoryLength / 5.0));

	float4 SumDiffuseDirectRadianceVariance = 
		float4(KernelWeightGaussian3x3[0] * CenterRadianceVariance.rgb,
		 KernelWeightGaussian3x3[0] * KernelWeightGaussian3x3[0] * CenterRadianceVariance.w * CenterRadianceVariance.w);
	float SumDiffuseDirectWeight = KernelWeightGaussian3x3[0];

	// Variance based filtering
    float CenterLuminance = RadianceToLuminance(CenterRadianceVariance.rgb);
    float CenterVariance = CenterRadianceVariance.a;
	// Compute tolerance for difference in luminance when filtering
    float CenterPhiLIlluminationInv = 1.0 / max(1.0e-4, UB.DilatedConvolutionLuminanceSize * sqrt(CenterVariance));

    float LuminanceWeightRelaxation = 1.0; // TODO make this useful

    float NormalWeightRelaxation = GetNormalWeightRelaxation(PixelLobeAngleFraction);

    [unroll]
    for (int PixelYOffset = -1; PixelYOffset <= 1; PixelYOffset++)
    {
        [unroll]
        for (int PixelXOffset = -1; PixelXOffset <= 1; PixelXOffset++)
        {
			if(PixelXOffset == 0 && PixelYOffset == 0) continue; // Already added center pixel
            float2 SampleFilmPosition = CenterFilmPosition + float2(PixelXOffset, PixelYOffset) * DilatedStepSize;
			if(IsOutOfFilm(SampleFilmPosition)) continue; // Out of film
            float2 SampleUV = SampleFilmPosition * C.InvFilmDimensions;
			float KernelWeight = KernelWeightGaussian3x3[abs(PixelXOffset)] * KernelWeightGaussian3x3[abs(PixelYOffset)];

			// Diffuse direct
			if(bSurface) {
				float3 SampleNormal = normalize(2.f * G_Normal.SampleLevel(PointEdgeSampler, SampleUV, 0).xyz - 1.f);
				float SampleReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, SampleUV, 0).r;
				float SampleLinearDepth = ReversedZDepthToLinearDepth(C, SampleReversedZDepth);

				// Calculating sample world position
				float3 SampleWorldPosition = RecoverWorldPositionNDC2(C, UVToNDC2(SampleUV), SampleLinearDepth);

				// Calculating geometry weight for diffuse and specular
				float SampleWeight = GetPlaneDistanceWeight(SampleWorldPosition, CenterWorldPosition, CenterNormal, CenterLinearDepth);
				SampleWeight *= KernelWeight;

				SampleWeight *= NormalWeight(CenterNormal, SampleNormal, NormalWeightRelaxation);

				if (SampleWeight > 1e-4)
				{
					float4 SampledRadianceVariance = DilatedFilterInputDiffuseDirectRadianceTexture.SampleLevel(PointEdgeSampler, SampleUV, 0);
					float SampleLuminance = RadianceToLuminance(SampledRadianceVariance.rgb);

					// Larget the variance, more tolerance for luminace differences
					float LuminanceWeight = abs(CenterLuminance - SampleLuminance) * CenterPhiLIlluminationInv;
					LuminanceWeight = min(10.f, LuminanceWeight);
					LuminanceWeight *= LuminanceWeightRelaxation;

					SampleWeight *= exp(-LuminanceWeight);

					SumDiffuseDirectWeight += SampleWeight;
					SumDiffuseDirectRadianceVariance += float4(SampleWeight.xxx, SampleWeight * SampleWeight) * SampledRadianceVariance;
				}
			}
        }
    }

    float4 FilteredRadianceVariance = float4(SumDiffuseDirectRadianceVariance / float4(SumDiffuseDirectWeight.xxx, SumDiffuseDirectWeight * SumDiffuseDirectWeight));
#ifdef LAST_PASS
	// Write history back to the texture in the last pass for visualization purposes
	FilteredRadianceVariance.w       = HistoryLength;
#endif
	if(bSurface) RWDilatedFilterOutputFilteredDiffuseDirectRadiance[CenterPixelCoords] = FilteredRadianceVariance;
}
