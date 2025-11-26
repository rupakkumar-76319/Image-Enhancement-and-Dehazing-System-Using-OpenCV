from i_o_Loader.loader import load_image
from i_o_Loader.saver import save_image
from image_enhancement_fogRemoval_dehazing.image_enhancement import enhance_image
from image_enhancement_fogRemoval_dehazing.dehazing import remove_Fog

image_enhanced = load_image("M:\ImageProcessing\input\image_for_enhancement.jpg")
enhanced = enhance_image(image_enhanced)
save_image("m:\ImageProcessing\Output\enhanced_image.jpg", enhanced)

image_dehazing01= load_image(r"M:\ImageProcessing\input\foggy_Image.jpg")
fog_removed01 = remove_Fog(image_dehazing01)
save_image("Output/fog_removed_image.jpg", fog_removed01)

image_dehazing02= load_image(r"M:\ImageProcessing\input\src.jpg")
fog_removed02 = remove_Fog(image_dehazing02)
save_image("Output/fog_removed_src.jpg", fog_removed02 )

print("Processing completed.")