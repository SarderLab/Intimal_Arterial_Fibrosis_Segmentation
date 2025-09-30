import numpy as np
import cv2
import tiffslide
from shapely.geometry import Point, Polygon
from PIL import Image, ImageDraw
import os

# Function to get the annotation ID
def get_annotation_id(gc, item_id, annotation_name):
    annotations = gc.get(f'annotation', parameters={'itemId': item_id.strip()})
    for annotation in annotations:
        if annotation['annotation']['name'] == annotation_name:
            return annotation['_id']
    raise ValueError(f"Annotation with name not '{annotation_name}' found for item id {item_id}.")

# Function to get the annotation elements
def get_annotation_elements(gc, annotation_id):
    annotation = gc.get(f'annotation/{annotation_id}')
    if 'elements' in annotation['annotation']:
        return annotation['annotation']['elements']
    else:
        raise ValueError(f"'elements' key not found in annotation with ID {annotation_id}")

# Function to process the point annotation elements
def process_point_annotation_elements(elements):
    points = []
    for element in elements:
        if element['type'] == 'point':
            points.append(Point(element['center'][:2]))
        else:
            raise ValueError(f"Unsupported element type: {element['type']}. Expected 'point'.")
    return points

# Function to process the annotation elements
def process_annotation_elements(elements):
    labels = {}
    for element in elements:
        label = element.get('label', {}).get('value', "unknown")
        if label:
            if label not in labels:
                labels[label] = []
            if 'points' in element:
                labels[label].append(np.array(element['points'])[:, :2])
            else:
                raise ValueError(f"Key 'points' key not found in element`. Skipping this element.")

    return labels

# Function to get the polygons
def find_closest_polygon_to_point(point, polygons):
    closest_polygon = None
    min_distance = float('inf')
    
    for poly in polygons:
        polygon = Polygon(poly)
        
        if polygon.contains(point):
            return poly
        
        distance = point.distance(polygon)
        if distance < min_distance:
            min_distance = distance
            closest_polygon = poly
            
    return closest_polygon

# Function to get the parent polygons
def find_parent_polygon_to_point(point, polygons):
    """
    Find the parent polygon that contains the given point.
    """
    for poly in polygons:
        polygon = Polygon(poly)
        
        if polygon.contains(point):
            return poly
    return None

def check_poly_in_parent(polygon, parent_polygons):
    """
    Check if polygon is bound inside of the parent polygon
    """
    child_polygon = Polygon(polygon)
    for parent_polygon in parent_polygons:
        if parent_polygon.contains(child_polygon):
            return True
    return False

# Function to save the cropped artery image
def save_cropped_polygon_image(svs_file_path, poly, output_cropped_path, margin=10, save_flag=True):
    polygon = Polygon(poly)

    slide = tiffslide.TiffSlide(svs_file_path)
    slide_dims = slide.level_dimensions[0]

    x_min, y_min, x_max, y_max = polygon.bounds

    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(slide_dims[0], int(x_max) + margin)
    y_max = min(slide_dims[1], int(y_max) + margin)

    region = slide.read_region((x_min, y_min), 0, (x_max - x_min, y_max - y_min))
    region_np = np.array(region.convert("RGB"))
    base, ext = os.path.splitext(output_cropped_path)
    output_cropped_path = f"{base}_w{region_np.shape[1]}_h{region_np.shape[0]}{ext}"
    if save_flag:
        cv2.imwrite(output_cropped_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))
    return x_min, y_min, x_max, y_max

# def save_cropped_polygon_image_and_mask(svs_file_path, poly, output_cropped_path, output_mask_path, output_overlay_path, margin=10):
#     polygon = Polygon(poly)

#     slide = tiffslide.TiffSlide(svs_file_path)
#     slide_dims = slide.level_dimensions[0]

#     x_min, y_min, x_max, y_max = polygon.bounds

#     x_min = max(0, int(x_min) - margin)
#     y_min = max(0, int(y_min) - margin)
#     x_max = min(slide_dims[0], int(x_max) + margin)
#     y_max = min(slide_dims[1], int(y_max) + margin)

#     region = slide.read_region((x_min, y_min), 0, (x_max - x_min, y_max - y_min))
#     region_np = np.array(region.convert("RGB"))
#     cv2.imwrite(output_cropped_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))

#     mask_np = save_cropped_polygon_mask(mask_poly, x_min, y_min, width, height)

#     # Save overlay
#     overlay = save_overlay(region_np, mask_np)
#     cv2.imwrite(output_overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
#     return x_min, y_min, x_max, y_max

def find_inner_outer_polygons(point, polygons):
    """
    Find the inner and outer polygons that contain the given point.
    """
    containing_polygons = [Polygon(poly) for poly in polygons if Polygon(poly).contains(point)]

    if len(containing_polygons) < 2:
        raise ValueError("Less than 2 enclosing polygons found for the point. Skipping...")

    # Sort polygons by area (outer has larger area)
    containing_polygons.sort(key=lambda p: p.area)
    inner_poly = containing_polygons[0]
    outer_poly = containing_polygons[-1]

    if not outer_poly.contains(inner_poly):
        raise ValueError("Inner polygon is not inside the outer polygon. Skipping...")

    return inner_poly, outer_poly

def save_double_contour_mask_from_point(
    svs_file_path,
    point,
    polygons,
    output_cropped_path,
    output_mask_path,
    output_overlay_path,
    margin=10
):
    """
    Save a cropped RGB image and binary mask where the mask is the area between
    the inner and outer contours that both contain the point.
    """
    num_polygons = 0
    slide = tiffslide.TiffSlide(svs_file_path)
    slide_dims = slide.level_dimensions[0]

    inner_poly, outer_poly = find_inner_outer_polygons(point, polygons)

    # Define crop bounds from outer polygon
    x_min, y_min, x_max, y_max = outer_poly.bounds
    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(slide_dims[0], int(x_max) + margin)
    y_max = min(slide_dims[1], int(y_max) + margin)

    width = x_max - x_min
    height = y_max - y_min

    # Crop image
    region = slide.read_region((x_min, y_min), 0, (width, height)).convert("RGB")
    region_np = np.array(region)

    # Create mask between inner and outer polygon
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    # Draw outer polygon (full white fill)
    outer_coords = [(x - x_min, y - y_min) for x, y in outer_poly.exterior.coords]
    draw.polygon(outer_coords, fill=1)

    # Draw inner polygon (black fill to cut hole)
    inner_coords = [(x - x_min, y - y_min) for x, y in inner_poly.exterior.coords]
    draw.polygon(inner_coords, fill=0)

    mask_np = np.array(mask_img)

    # Save image
    cv2.imwrite(output_cropped_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))

    # Save binary mask
    Image.fromarray((mask_np * 255).astype(np.uint8)).save(output_mask_path)

    # Save overlay
    overlay = save_overlay(region_np, mask_np)
    cv2.imwrite(output_overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return x_min, y_min, x_max, y_max

def save_overlay(region_np, mask_np, alpha=0.5):
    """
    Save the overlay of the cropped image and mask.
    """
    overlay = region_np.copy()
    colored_mask = np.zeros_like(region_np)
    colored_mask[mask_np.astype(bool)] = [255, 0, 0]  # Red overlay for mask

    cv2.addWeighted(colored_mask, alpha, overlay, 1 - alpha, 0, overlay)
    return overlay

def save_cropped_polygon_mask(poly, x_min, y_min, width, height):
    """
    Save the cropped polygon mask from WSI using tiffslide and shapely.
    """
    polygon = Polygon(poly)

    # Generate aligned binary mask
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    adjusted_coords = [(x - x_min, y - y_min) for x, y in polygon.exterior.coords]
    draw.polygon(adjusted_coords, outline=1, fill=1)
    mask_np = np.array(mask_img)
    return mask_np
