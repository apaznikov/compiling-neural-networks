; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define { ptr, ptr, i64, [2 x i64], [2 x i64] } @relu_mm(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr %14, ptr %15, i64 %16, i64 %17, i64 %18, ptr %19, ptr %20, i64 %21, i64 %22, i64 %23, i64 %24, i64 %25) {
  %27 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %19, 0
  %28 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %27, ptr %20, 1
  %29 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %28, i64 %21, 2
  %30 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %29, i64 %22, 3, 0
  %31 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %30, i64 %24, 4, 0
  %32 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %31, i64 %23, 3, 1
  %33 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %32, i64 %25, 4, 1
  br label %34

34:                                               ; preds = %469, %26
  %35 = phi i64 [ %470, %469 ], [ 0, %26 ]
  %36 = icmp slt i64 %35, 256
  br i1 %36, label %37, label %471

37:                                               ; preds = %34
  br label %38

38:                                               ; preds = %467, %37
  %39 = phi i64 [ %468, %467 ], [ 0, %37 ]
  %40 = icmp slt i64 %39, 256
  br i1 %40, label %41, label %469

41:                                               ; preds = %38
  %42 = alloca [8 x <32 x float>], i64 1, align 128
  %43 = alloca [8 x <32 x float>], i64 1, align 128
  %44 = alloca [8 x <32 x float>], i64 1, align 128
  %45 = alloca [8 x <32 x float>], i64 1, align 128
  %46 = alloca [8 x <32 x float>], i64 1, align 128
  %47 = mul nsw i64 %35, 256
  %48 = add i64 %47, %39
  store [8 x <32 x float>] zeroinitializer, ptr %42, align 128
  br label %49

49:                                               ; preds = %52, %41
  %50 = phi i64 [ %59, %52 ], [ 0, %41 ]
  %51 = icmp slt i64 %50, 8
  br i1 %51, label %52, label %60

52:                                               ; preds = %49
  %53 = getelementptr inbounds nuw <32 x float>, ptr %42, i64 %50
  %54 = load <32 x float>, ptr %53, align 128
  %55 = getelementptr float, ptr %20, i64 %48
  %56 = mul i64 %50, 256
  %57 = add i64 %56, 0
  %58 = getelementptr float, ptr %55, i64 %57
  store <32 x float> %54, ptr %58, align 4
  %59 = add i64 %50, 1
  br label %49

60:                                               ; preds = %49
  br label %61

61:                                               ; preds = %64, %60
  %62 = phi i64 [ %71, %64 ], [ 0, %60 ]
  %63 = icmp slt i64 %62, 8
  br i1 %63, label %64, label %72

64:                                               ; preds = %61
  %65 = getelementptr float, ptr %20, i64 %48
  %66 = mul i64 %62, 256
  %67 = add i64 %66, 0
  %68 = getelementptr float, ptr %65, i64 %67
  %69 = load <32 x float>, ptr %68, align 4
  %70 = getelementptr inbounds nuw <32 x float>, ptr %43, i64 %62
  store <32 x float> %69, ptr %70, align 128
  %71 = add i64 %62, 1
  br label %61

72:                                               ; preds = %61
  %73 = load [8 x <32 x float>], ptr %43, align 128
  br label %74

74:                                               ; preds = %105, %72
  %75 = phi i64 [ %395, %105 ], [ 0, %72 ]
  %76 = phi [8 x <32 x float>] [ %394, %105 ], [ %73, %72 ]
  %77 = icmp slt i64 %75, 256
  br i1 %77, label %78, label %396

78:                                               ; preds = %74
  %79 = alloca [8 x <8 x float>], i64 1, align 32
  %80 = alloca [8 x <32 x float>], i64 1, align 128
  br label %81

81:                                               ; preds = %84, %78
  %82 = phi i64 [ %91, %84 ], [ 0, %78 ]
  %83 = icmp slt i64 %82, 8
  br i1 %83, label %84, label %92

84:                                               ; preds = %81
  %85 = add i64 %35, %82
  %86 = mul i64 %85, 256
  %87 = add i64 %86, %75
  %88 = getelementptr float, ptr %1, i64 %87
  %89 = load <8 x float>, ptr %88, align 4
  %90 = getelementptr inbounds nuw <8 x float>, ptr %79, i64 %82
  store <8 x float> %89, ptr %90, align 32
  %91 = add i64 %82, 1
  br label %81

92:                                               ; preds = %81
  %93 = load [8 x <8 x float>], ptr %79, align 32
  br label %94

94:                                               ; preds = %97, %92
  %95 = phi i64 [ %104, %97 ], [ 0, %92 ]
  %96 = icmp slt i64 %95, 8
  br i1 %96, label %97, label %105

97:                                               ; preds = %94
  %98 = add i64 %75, %95
  %99 = mul i64 %98, 256
  %100 = add i64 %99, %39
  %101 = getelementptr float, ptr %8, i64 %100
  %102 = load <32 x float>, ptr %101, align 4
  %103 = getelementptr inbounds nuw <32 x float>, ptr %80, i64 %95
  store <32 x float> %102, ptr %103, align 128
  %104 = add i64 %95, 1
  br label %94

105:                                              ; preds = %94
  %106 = load [8 x <32 x float>], ptr %80, align 128
  %107 = extractvalue [8 x <32 x float>] %106, 0
  %108 = extractvalue [8 x <8 x float>] %93, 0
  %109 = extractelement <8 x float> %108, i64 0
  %110 = insertelement <32 x float> poison, float %109, i32 0
  %111 = shufflevector <32 x float> %110, <32 x float> poison, <32 x i32> zeroinitializer
  %112 = extractvalue [8 x <32 x float>] %76, 0
  %113 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %111, <32 x float> %107, <32 x float> %112)
  %114 = extractvalue [8 x <8 x float>] %93, 1
  %115 = extractelement <8 x float> %114, i64 0
  %116 = insertelement <32 x float> poison, float %115, i32 0
  %117 = shufflevector <32 x float> %116, <32 x float> poison, <32 x i32> zeroinitializer
  %118 = extractvalue [8 x <32 x float>] %76, 1
  %119 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %117, <32 x float> %107, <32 x float> %118)
  %120 = extractvalue [8 x <8 x float>] %93, 2
  %121 = extractelement <8 x float> %120, i64 0
  %122 = insertelement <32 x float> poison, float %121, i32 0
  %123 = shufflevector <32 x float> %122, <32 x float> poison, <32 x i32> zeroinitializer
  %124 = extractvalue [8 x <32 x float>] %76, 2
  %125 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %123, <32 x float> %107, <32 x float> %124)
  %126 = extractvalue [8 x <8 x float>] %93, 3
  %127 = extractelement <8 x float> %126, i64 0
  %128 = insertelement <32 x float> poison, float %127, i32 0
  %129 = shufflevector <32 x float> %128, <32 x float> poison, <32 x i32> zeroinitializer
  %130 = extractvalue [8 x <32 x float>] %76, 3
  %131 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %129, <32 x float> %107, <32 x float> %130)
  %132 = extractvalue [8 x <8 x float>] %93, 4
  %133 = extractelement <8 x float> %132, i64 0
  %134 = insertelement <32 x float> poison, float %133, i32 0
  %135 = shufflevector <32 x float> %134, <32 x float> poison, <32 x i32> zeroinitializer
  %136 = extractvalue [8 x <32 x float>] %76, 4
  %137 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %135, <32 x float> %107, <32 x float> %136)
  %138 = extractvalue [8 x <8 x float>] %93, 5
  %139 = extractelement <8 x float> %138, i64 0
  %140 = insertelement <32 x float> poison, float %139, i32 0
  %141 = shufflevector <32 x float> %140, <32 x float> poison, <32 x i32> zeroinitializer
  %142 = extractvalue [8 x <32 x float>] %76, 5
  %143 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %141, <32 x float> %107, <32 x float> %142)
  %144 = extractvalue [8 x <8 x float>] %93, 6
  %145 = extractelement <8 x float> %144, i64 0
  %146 = insertelement <32 x float> poison, float %145, i32 0
  %147 = shufflevector <32 x float> %146, <32 x float> poison, <32 x i32> zeroinitializer
  %148 = extractvalue [8 x <32 x float>] %76, 6
  %149 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %147, <32 x float> %107, <32 x float> %148)
  %150 = extractvalue [8 x <8 x float>] %93, 7
  %151 = extractelement <8 x float> %150, i64 0
  %152 = insertelement <32 x float> poison, float %151, i32 0
  %153 = shufflevector <32 x float> %152, <32 x float> poison, <32 x i32> zeroinitializer
  %154 = extractvalue [8 x <32 x float>] %76, 7
  %155 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %153, <32 x float> %107, <32 x float> %154)
  %156 = extractvalue [8 x <32 x float>] %106, 1
  %157 = extractelement <8 x float> %108, i64 1
  %158 = insertelement <32 x float> poison, float %157, i32 0
  %159 = shufflevector <32 x float> %158, <32 x float> poison, <32 x i32> zeroinitializer
  %160 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %159, <32 x float> %156, <32 x float> %113)
  %161 = extractelement <8 x float> %114, i64 1
  %162 = insertelement <32 x float> poison, float %161, i32 0
  %163 = shufflevector <32 x float> %162, <32 x float> poison, <32 x i32> zeroinitializer
  %164 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %163, <32 x float> %156, <32 x float> %119)
  %165 = extractelement <8 x float> %120, i64 1
  %166 = insertelement <32 x float> poison, float %165, i32 0
  %167 = shufflevector <32 x float> %166, <32 x float> poison, <32 x i32> zeroinitializer
  %168 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %167, <32 x float> %156, <32 x float> %125)
  %169 = extractelement <8 x float> %126, i64 1
  %170 = insertelement <32 x float> poison, float %169, i32 0
  %171 = shufflevector <32 x float> %170, <32 x float> poison, <32 x i32> zeroinitializer
  %172 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %171, <32 x float> %156, <32 x float> %131)
  %173 = extractelement <8 x float> %132, i64 1
  %174 = insertelement <32 x float> poison, float %173, i32 0
  %175 = shufflevector <32 x float> %174, <32 x float> poison, <32 x i32> zeroinitializer
  %176 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %175, <32 x float> %156, <32 x float> %137)
  %177 = extractelement <8 x float> %138, i64 1
  %178 = insertelement <32 x float> poison, float %177, i32 0
  %179 = shufflevector <32 x float> %178, <32 x float> poison, <32 x i32> zeroinitializer
  %180 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %179, <32 x float> %156, <32 x float> %143)
  %181 = extractelement <8 x float> %144, i64 1
  %182 = insertelement <32 x float> poison, float %181, i32 0
  %183 = shufflevector <32 x float> %182, <32 x float> poison, <32 x i32> zeroinitializer
  %184 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %183, <32 x float> %156, <32 x float> %149)
  %185 = extractelement <8 x float> %150, i64 1
  %186 = insertelement <32 x float> poison, float %185, i32 0
  %187 = shufflevector <32 x float> %186, <32 x float> poison, <32 x i32> zeroinitializer
  %188 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %187, <32 x float> %156, <32 x float> %155)
  %189 = extractvalue [8 x <32 x float>] %106, 2
  %190 = extractelement <8 x float> %108, i64 2
  %191 = insertelement <32 x float> poison, float %190, i32 0
  %192 = shufflevector <32 x float> %191, <32 x float> poison, <32 x i32> zeroinitializer
  %193 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %192, <32 x float> %189, <32 x float> %160)
  %194 = extractelement <8 x float> %114, i64 2
  %195 = insertelement <32 x float> poison, float %194, i32 0
  %196 = shufflevector <32 x float> %195, <32 x float> poison, <32 x i32> zeroinitializer
  %197 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %196, <32 x float> %189, <32 x float> %164)
  %198 = extractelement <8 x float> %120, i64 2
  %199 = insertelement <32 x float> poison, float %198, i32 0
  %200 = shufflevector <32 x float> %199, <32 x float> poison, <32 x i32> zeroinitializer
  %201 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %200, <32 x float> %189, <32 x float> %168)
  %202 = extractelement <8 x float> %126, i64 2
  %203 = insertelement <32 x float> poison, float %202, i32 0
  %204 = shufflevector <32 x float> %203, <32 x float> poison, <32 x i32> zeroinitializer
  %205 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %204, <32 x float> %189, <32 x float> %172)
  %206 = extractelement <8 x float> %132, i64 2
  %207 = insertelement <32 x float> poison, float %206, i32 0
  %208 = shufflevector <32 x float> %207, <32 x float> poison, <32 x i32> zeroinitializer
  %209 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %208, <32 x float> %189, <32 x float> %176)
  %210 = extractelement <8 x float> %138, i64 2
  %211 = insertelement <32 x float> poison, float %210, i32 0
  %212 = shufflevector <32 x float> %211, <32 x float> poison, <32 x i32> zeroinitializer
  %213 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %212, <32 x float> %189, <32 x float> %180)
  %214 = extractelement <8 x float> %144, i64 2
  %215 = insertelement <32 x float> poison, float %214, i32 0
  %216 = shufflevector <32 x float> %215, <32 x float> poison, <32 x i32> zeroinitializer
  %217 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %216, <32 x float> %189, <32 x float> %184)
  %218 = extractelement <8 x float> %150, i64 2
  %219 = insertelement <32 x float> poison, float %218, i32 0
  %220 = shufflevector <32 x float> %219, <32 x float> poison, <32 x i32> zeroinitializer
  %221 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %220, <32 x float> %189, <32 x float> %188)
  %222 = extractvalue [8 x <32 x float>] %106, 3
  %223 = extractelement <8 x float> %108, i64 3
  %224 = insertelement <32 x float> poison, float %223, i32 0
  %225 = shufflevector <32 x float> %224, <32 x float> poison, <32 x i32> zeroinitializer
  %226 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %225, <32 x float> %222, <32 x float> %193)
  %227 = extractelement <8 x float> %114, i64 3
  %228 = insertelement <32 x float> poison, float %227, i32 0
  %229 = shufflevector <32 x float> %228, <32 x float> poison, <32 x i32> zeroinitializer
  %230 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %229, <32 x float> %222, <32 x float> %197)
  %231 = extractelement <8 x float> %120, i64 3
  %232 = insertelement <32 x float> poison, float %231, i32 0
  %233 = shufflevector <32 x float> %232, <32 x float> poison, <32 x i32> zeroinitializer
  %234 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %233, <32 x float> %222, <32 x float> %201)
  %235 = extractelement <8 x float> %126, i64 3
  %236 = insertelement <32 x float> poison, float %235, i32 0
  %237 = shufflevector <32 x float> %236, <32 x float> poison, <32 x i32> zeroinitializer
  %238 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %237, <32 x float> %222, <32 x float> %205)
  %239 = extractelement <8 x float> %132, i64 3
  %240 = insertelement <32 x float> poison, float %239, i32 0
  %241 = shufflevector <32 x float> %240, <32 x float> poison, <32 x i32> zeroinitializer
  %242 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %241, <32 x float> %222, <32 x float> %209)
  %243 = extractelement <8 x float> %138, i64 3
  %244 = insertelement <32 x float> poison, float %243, i32 0
  %245 = shufflevector <32 x float> %244, <32 x float> poison, <32 x i32> zeroinitializer
  %246 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %245, <32 x float> %222, <32 x float> %213)
  %247 = extractelement <8 x float> %144, i64 3
  %248 = insertelement <32 x float> poison, float %247, i32 0
  %249 = shufflevector <32 x float> %248, <32 x float> poison, <32 x i32> zeroinitializer
  %250 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %249, <32 x float> %222, <32 x float> %217)
  %251 = extractelement <8 x float> %150, i64 3
  %252 = insertelement <32 x float> poison, float %251, i32 0
  %253 = shufflevector <32 x float> %252, <32 x float> poison, <32 x i32> zeroinitializer
  %254 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %253, <32 x float> %222, <32 x float> %221)
  %255 = extractvalue [8 x <32 x float>] %106, 4
  %256 = extractelement <8 x float> %108, i64 4
  %257 = insertelement <32 x float> poison, float %256, i32 0
  %258 = shufflevector <32 x float> %257, <32 x float> poison, <32 x i32> zeroinitializer
  %259 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %258, <32 x float> %255, <32 x float> %226)
  %260 = extractelement <8 x float> %114, i64 4
  %261 = insertelement <32 x float> poison, float %260, i32 0
  %262 = shufflevector <32 x float> %261, <32 x float> poison, <32 x i32> zeroinitializer
  %263 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %262, <32 x float> %255, <32 x float> %230)
  %264 = extractelement <8 x float> %120, i64 4
  %265 = insertelement <32 x float> poison, float %264, i32 0
  %266 = shufflevector <32 x float> %265, <32 x float> poison, <32 x i32> zeroinitializer
  %267 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %266, <32 x float> %255, <32 x float> %234)
  %268 = extractelement <8 x float> %126, i64 4
  %269 = insertelement <32 x float> poison, float %268, i32 0
  %270 = shufflevector <32 x float> %269, <32 x float> poison, <32 x i32> zeroinitializer
  %271 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %270, <32 x float> %255, <32 x float> %238)
  %272 = extractelement <8 x float> %132, i64 4
  %273 = insertelement <32 x float> poison, float %272, i32 0
  %274 = shufflevector <32 x float> %273, <32 x float> poison, <32 x i32> zeroinitializer
  %275 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %274, <32 x float> %255, <32 x float> %242)
  %276 = extractelement <8 x float> %138, i64 4
  %277 = insertelement <32 x float> poison, float %276, i32 0
  %278 = shufflevector <32 x float> %277, <32 x float> poison, <32 x i32> zeroinitializer
  %279 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %278, <32 x float> %255, <32 x float> %246)
  %280 = extractelement <8 x float> %144, i64 4
  %281 = insertelement <32 x float> poison, float %280, i32 0
  %282 = shufflevector <32 x float> %281, <32 x float> poison, <32 x i32> zeroinitializer
  %283 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %282, <32 x float> %255, <32 x float> %250)
  %284 = extractelement <8 x float> %150, i64 4
  %285 = insertelement <32 x float> poison, float %284, i32 0
  %286 = shufflevector <32 x float> %285, <32 x float> poison, <32 x i32> zeroinitializer
  %287 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %286, <32 x float> %255, <32 x float> %254)
  %288 = extractvalue [8 x <32 x float>] %106, 5
  %289 = extractelement <8 x float> %108, i64 5
  %290 = insertelement <32 x float> poison, float %289, i32 0
  %291 = shufflevector <32 x float> %290, <32 x float> poison, <32 x i32> zeroinitializer
  %292 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %291, <32 x float> %288, <32 x float> %259)
  %293 = extractelement <8 x float> %114, i64 5
  %294 = insertelement <32 x float> poison, float %293, i32 0
  %295 = shufflevector <32 x float> %294, <32 x float> poison, <32 x i32> zeroinitializer
  %296 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %295, <32 x float> %288, <32 x float> %263)
  %297 = extractelement <8 x float> %120, i64 5
  %298 = insertelement <32 x float> poison, float %297, i32 0
  %299 = shufflevector <32 x float> %298, <32 x float> poison, <32 x i32> zeroinitializer
  %300 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %299, <32 x float> %288, <32 x float> %267)
  %301 = extractelement <8 x float> %126, i64 5
  %302 = insertelement <32 x float> poison, float %301, i32 0
  %303 = shufflevector <32 x float> %302, <32 x float> poison, <32 x i32> zeroinitializer
  %304 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %303, <32 x float> %288, <32 x float> %271)
  %305 = extractelement <8 x float> %132, i64 5
  %306 = insertelement <32 x float> poison, float %305, i32 0
  %307 = shufflevector <32 x float> %306, <32 x float> poison, <32 x i32> zeroinitializer
  %308 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %307, <32 x float> %288, <32 x float> %275)
  %309 = extractelement <8 x float> %138, i64 5
  %310 = insertelement <32 x float> poison, float %309, i32 0
  %311 = shufflevector <32 x float> %310, <32 x float> poison, <32 x i32> zeroinitializer
  %312 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %311, <32 x float> %288, <32 x float> %279)
  %313 = extractelement <8 x float> %144, i64 5
  %314 = insertelement <32 x float> poison, float %313, i32 0
  %315 = shufflevector <32 x float> %314, <32 x float> poison, <32 x i32> zeroinitializer
  %316 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %315, <32 x float> %288, <32 x float> %283)
  %317 = extractelement <8 x float> %150, i64 5
  %318 = insertelement <32 x float> poison, float %317, i32 0
  %319 = shufflevector <32 x float> %318, <32 x float> poison, <32 x i32> zeroinitializer
  %320 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %319, <32 x float> %288, <32 x float> %287)
  %321 = extractvalue [8 x <32 x float>] %106, 6
  %322 = extractelement <8 x float> %108, i64 6
  %323 = insertelement <32 x float> poison, float %322, i32 0
  %324 = shufflevector <32 x float> %323, <32 x float> poison, <32 x i32> zeroinitializer
  %325 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %324, <32 x float> %321, <32 x float> %292)
  %326 = extractelement <8 x float> %114, i64 6
  %327 = insertelement <32 x float> poison, float %326, i32 0
  %328 = shufflevector <32 x float> %327, <32 x float> poison, <32 x i32> zeroinitializer
  %329 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %328, <32 x float> %321, <32 x float> %296)
  %330 = extractelement <8 x float> %120, i64 6
  %331 = insertelement <32 x float> poison, float %330, i32 0
  %332 = shufflevector <32 x float> %331, <32 x float> poison, <32 x i32> zeroinitializer
  %333 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %332, <32 x float> %321, <32 x float> %300)
  %334 = extractelement <8 x float> %126, i64 6
  %335 = insertelement <32 x float> poison, float %334, i32 0
  %336 = shufflevector <32 x float> %335, <32 x float> poison, <32 x i32> zeroinitializer
  %337 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %336, <32 x float> %321, <32 x float> %304)
  %338 = extractelement <8 x float> %132, i64 6
  %339 = insertelement <32 x float> poison, float %338, i32 0
  %340 = shufflevector <32 x float> %339, <32 x float> poison, <32 x i32> zeroinitializer
  %341 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %340, <32 x float> %321, <32 x float> %308)
  %342 = extractelement <8 x float> %138, i64 6
  %343 = insertelement <32 x float> poison, float %342, i32 0
  %344 = shufflevector <32 x float> %343, <32 x float> poison, <32 x i32> zeroinitializer
  %345 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %344, <32 x float> %321, <32 x float> %312)
  %346 = extractelement <8 x float> %144, i64 6
  %347 = insertelement <32 x float> poison, float %346, i32 0
  %348 = shufflevector <32 x float> %347, <32 x float> poison, <32 x i32> zeroinitializer
  %349 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %348, <32 x float> %321, <32 x float> %316)
  %350 = extractelement <8 x float> %150, i64 6
  %351 = insertelement <32 x float> poison, float %350, i32 0
  %352 = shufflevector <32 x float> %351, <32 x float> poison, <32 x i32> zeroinitializer
  %353 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %352, <32 x float> %321, <32 x float> %320)
  %354 = extractvalue [8 x <32 x float>] %106, 7
  %355 = extractelement <8 x float> %108, i64 7
  %356 = insertelement <32 x float> poison, float %355, i32 0
  %357 = shufflevector <32 x float> %356, <32 x float> poison, <32 x i32> zeroinitializer
  %358 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %357, <32 x float> %354, <32 x float> %325)
  %359 = insertvalue [8 x <32 x float>] zeroinitializer, <32 x float> %358, 0
  %360 = extractelement <8 x float> %114, i64 7
  %361 = insertelement <32 x float> poison, float %360, i32 0
  %362 = shufflevector <32 x float> %361, <32 x float> poison, <32 x i32> zeroinitializer
  %363 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %362, <32 x float> %354, <32 x float> %329)
  %364 = insertvalue [8 x <32 x float>] %359, <32 x float> %363, 1
  %365 = extractelement <8 x float> %120, i64 7
  %366 = insertelement <32 x float> poison, float %365, i32 0
  %367 = shufflevector <32 x float> %366, <32 x float> poison, <32 x i32> zeroinitializer
  %368 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %367, <32 x float> %354, <32 x float> %333)
  %369 = insertvalue [8 x <32 x float>] %364, <32 x float> %368, 2
  %370 = extractelement <8 x float> %126, i64 7
  %371 = insertelement <32 x float> poison, float %370, i32 0
  %372 = shufflevector <32 x float> %371, <32 x float> poison, <32 x i32> zeroinitializer
  %373 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %372, <32 x float> %354, <32 x float> %337)
  %374 = insertvalue [8 x <32 x float>] %369, <32 x float> %373, 3
  %375 = extractelement <8 x float> %132, i64 7
  %376 = insertelement <32 x float> poison, float %375, i32 0
  %377 = shufflevector <32 x float> %376, <32 x float> poison, <32 x i32> zeroinitializer
  %378 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %377, <32 x float> %354, <32 x float> %341)
  %379 = insertvalue [8 x <32 x float>] %374, <32 x float> %378, 4
  %380 = extractelement <8 x float> %138, i64 7
  %381 = insertelement <32 x float> poison, float %380, i32 0
  %382 = shufflevector <32 x float> %381, <32 x float> poison, <32 x i32> zeroinitializer
  %383 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %382, <32 x float> %354, <32 x float> %345)
  %384 = insertvalue [8 x <32 x float>] %379, <32 x float> %383, 5
  %385 = extractelement <8 x float> %144, i64 7
  %386 = insertelement <32 x float> poison, float %385, i32 0
  %387 = shufflevector <32 x float> %386, <32 x float> poison, <32 x i32> zeroinitializer
  %388 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %387, <32 x float> %354, <32 x float> %349)
  %389 = insertvalue [8 x <32 x float>] %384, <32 x float> %388, 6
  %390 = extractelement <8 x float> %150, i64 7
  %391 = insertelement <32 x float> poison, float %390, i32 0
  %392 = shufflevector <32 x float> %391, <32 x float> poison, <32 x i32> zeroinitializer
  %393 = call <32 x float> @llvm.fmuladd.v32f32(<32 x float> %392, <32 x float> %354, <32 x float> %353)
  %394 = insertvalue [8 x <32 x float>] %389, <32 x float> %393, 7
  %395 = add i64 %75, 8
  br label %74

396:                                              ; preds = %74
  store [8 x <32 x float>] %76, ptr %44, align 128
  br label %397

397:                                              ; preds = %400, %396
  %398 = phi i64 [ %407, %400 ], [ 0, %396 ]
  %399 = icmp slt i64 %398, 8
  br i1 %399, label %400, label %408

400:                                              ; preds = %397
  %401 = getelementptr inbounds nuw <32 x float>, ptr %44, i64 %398
  %402 = load <32 x float>, ptr %401, align 128
  %403 = getelementptr float, ptr %20, i64 %48
  %404 = mul i64 %398, 256
  %405 = add i64 %404, 0
  %406 = getelementptr float, ptr %403, i64 %405
  store <32 x float> %402, ptr %406, align 4
  %407 = add i64 %398, 1
  br label %397

408:                                              ; preds = %397
  %409 = getelementptr float, ptr %15, i64 %39
  %410 = load <32 x float>, ptr %409, align 4
  br label %411

411:                                              ; preds = %414, %408
  %412 = phi i64 [ %421, %414 ], [ 0, %408 ]
  %413 = icmp slt i64 %412, 8
  br i1 %413, label %414, label %422

414:                                              ; preds = %411
  %415 = getelementptr float, ptr %20, i64 %48
  %416 = mul i64 %412, 256
  %417 = add i64 %416, 0
  %418 = getelementptr float, ptr %415, i64 %417
  %419 = load <32 x float>, ptr %418, align 4
  %420 = getelementptr inbounds nuw <32 x float>, ptr %45, i64 %412
  store <32 x float> %419, ptr %420, align 128
  %421 = add i64 %412, 1
  br label %411

422:                                              ; preds = %411
  %423 = load [8 x <32 x float>], ptr %45, align 128
  %424 = extractvalue [8 x <32 x float>] %423, 0
  %425 = fadd <32 x float> %424, %410
  %426 = extractvalue [8 x <32 x float>] %423, 1
  %427 = fadd <32 x float> %426, %410
  %428 = extractvalue [8 x <32 x float>] %423, 2
  %429 = fadd <32 x float> %428, %410
  %430 = extractvalue [8 x <32 x float>] %423, 3
  %431 = fadd <32 x float> %430, %410
  %432 = extractvalue [8 x <32 x float>] %423, 4
  %433 = fadd <32 x float> %432, %410
  %434 = extractvalue [8 x <32 x float>] %423, 5
  %435 = fadd <32 x float> %434, %410
  %436 = extractvalue [8 x <32 x float>] %423, 6
  %437 = fadd <32 x float> %436, %410
  %438 = extractvalue [8 x <32 x float>] %423, 7
  %439 = fadd <32 x float> %438, %410
  %440 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %425, <32 x float> zeroinitializer)
  %441 = insertvalue [8 x <32 x float>] poison, <32 x float> %440, 0
  %442 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %427, <32 x float> zeroinitializer)
  %443 = insertvalue [8 x <32 x float>] %441, <32 x float> %442, 1
  %444 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %429, <32 x float> zeroinitializer)
  %445 = insertvalue [8 x <32 x float>] %443, <32 x float> %444, 2
  %446 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %431, <32 x float> zeroinitializer)
  %447 = insertvalue [8 x <32 x float>] %445, <32 x float> %446, 3
  %448 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %433, <32 x float> zeroinitializer)
  %449 = insertvalue [8 x <32 x float>] %447, <32 x float> %448, 4
  %450 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %435, <32 x float> zeroinitializer)
  %451 = insertvalue [8 x <32 x float>] %449, <32 x float> %450, 5
  %452 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %437, <32 x float> zeroinitializer)
  %453 = insertvalue [8 x <32 x float>] %451, <32 x float> %452, 6
  %454 = call <32 x float> @llvm.maximum.v32f32(<32 x float> %439, <32 x float> zeroinitializer)
  %455 = insertvalue [8 x <32 x float>] %453, <32 x float> %454, 7
  store [8 x <32 x float>] %455, ptr %46, align 128
  br label %456

456:                                              ; preds = %459, %422
  %457 = phi i64 [ %466, %459 ], [ 0, %422 ]
  %458 = icmp slt i64 %457, 8
  br i1 %458, label %459, label %467

459:                                              ; preds = %456
  %460 = add i64 %35, %457
  %461 = getelementptr inbounds nuw <32 x float>, ptr %46, i64 %457
  %462 = load <32 x float>, ptr %461, align 128
  %463 = mul i64 %460, 256
  %464 = add i64 %463, %39
  %465 = getelementptr float, ptr %20, i64 %464
  store <32 x float> %462, ptr %465, align 4
  %466 = add i64 %457, 1
  br label %456

467:                                              ; preds = %456
  %468 = add i64 %39, 32
  br label %38

469:                                              ; preds = %38
  %470 = add i64 %35, 8
  br label %34

471:                                              ; preds = %34
  ret { ptr, ptr, i64, [2 x i64], [2 x i64] } %33
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare <32 x float> @llvm.maximum.v32f32(<32 x float>, <32 x float>) #0

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare <32 x float> @llvm.fmuladd.v32f32(<32 x float>, <32 x float>, <32 x float>) #0

attributes #0 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
