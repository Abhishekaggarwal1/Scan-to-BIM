using System;
using System.Collections.Generic;
using Newtonsoft.Json;

namespace ScanToBimRevit.Models
{
    public class ScanToBimModel
    {
        [JsonProperty("version")]
        public string Version { get; set; } = "1.0.0";

        [JsonProperty("metadata")]
        public MetadataDto Metadata { get; set; } = new MetadataDto();

        [JsonProperty("levels")]
        public List<LevelDto> Levels { get; set; } = new List<LevelDto>();

        [JsonProperty("walls")]
        public List<WallDto> Walls { get; set; } = new List<WallDto>();

        [JsonProperty("columns")]
        public List<ColumnDto> Columns { get; set; } = new List<ColumnDto>();

        [JsonProperty("beams")]
        public List<BeamDto> Beams { get; set; } = new List<BeamDto>();

        [JsonProperty("floors")]
        public List<FloorDto> Floors { get; set; } = new List<FloorDto>();

        [JsonProperty("ceilings")]
        public List<CeilingDto> Ceilings { get; set; } = new List<CeilingDto>();

        [JsonProperty("rooms")]
        public List<RoomDto> Rooms { get; set; } = new List<RoomDto>();

        [JsonProperty("directShapes")]
        public List<DirectShapeDto> DirectShapes { get; set; } = new List<DirectShapeDto>();
    }

    public class MetadataDto
    {
        [JsonProperty("sourceFile")]
        public string SourceFile { get; set; } = string.Empty;

        [JsonProperty("generatedAt")]
        public string GeneratedAt { get; set; } = string.Empty;

        [JsonProperty("units")]
        public string Units { get; set; } = "meters";

        [JsonProperty("totalPointsOriginal")]
        public long TotalPointsOriginal { get; set; }

        [JsonProperty("totalPointsProcessed")]
        public long TotalPointsProcessed { get; set; }
    }

    public class LevelDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("name")]
        public string Name { get; set; } = string.Empty;

        [JsonProperty("elevation")]
        public double Elevation { get; set; }

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class CenterlineDto
    {
        [JsonProperty("geometryType")]
        public string GeometryType { get; set; } = "Line";

        [JsonProperty("startPoint")]
        public List<double> StartPoint { get; set; } = new List<double>();

        [JsonProperty("endPoint")]
        public List<double> EndPoint { get; set; } = new List<double>();

        [JsonProperty("midPoint")]
        public List<double>? MidPoint { get; set; }

        [JsonProperty("radius")]
        public double? Radius { get; set; }

        [JsonProperty("center")]
        public List<double>? Center { get; set; }
    }

    public class ProvenanceDto
    {
        [JsonProperty("thicknessMeasured")]
        public bool ThicknessMeasured { get; set; }

        [JsonProperty("samplePointsCount")]
        public int SamplePointsCount { get; set; }

        [JsonProperty("pointToSurfaceDeviationRmse")]
        public double PointToSurfaceDeviationRmse { get; set; }

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class OpeningDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("category")]
        public string Category { get; set; } = "Door";

        [JsonProperty("offsetFromStart")]
        public double OffsetFromStart { get; set; }

        [JsonProperty("sillHeight")]
        public double SillHeight { get; set; }

        [JsonProperty("width")]
        public double Width { get; set; }

        [JsonProperty("height")]
        public double Height { get; set; }

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class WallDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("category")]
        public string Category { get; set; } = "ArchitecturalWall";

        [JsonProperty("baseLevelId")]
        public string BaseLevelId { get; set; } = string.Empty;

        [JsonProperty("topLevelId")]
        public string? TopLevelId { get; set; }

        [JsonProperty("unconnectedHeight")]
        public double UnconnectedHeight { get; set; }

        [JsonProperty("thickness")]
        public double Thickness { get; set; }

        [JsonProperty("centerline")]
        public CenterlineDto Centerline { get; set; } = new CenterlineDto();

        [JsonProperty("structural")]
        public bool Structural { get; set; }

        [JsonProperty("provenance")]
        public ProvenanceDto Provenance { get; set; } = new ProvenanceDto();

        [JsonProperty("openings")]
        public List<OpeningDto> Openings { get; set; } = new List<OpeningDto>();
    }

    public class ColumnDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("baseLevelId")]
        public string BaseLevelId { get; set; } = string.Empty;

        [JsonProperty("topLevelId")]
        public string? TopLevelId { get; set; }

        [JsonProperty("height")]
        public double Height { get; set; }

        [JsonProperty("profile")]
        public string Profile { get; set; } = "Rectangular";

        [JsonProperty("dimensions")]
        public List<double> Dimensions { get; set; } = new List<double>();

        [JsonProperty("location")]
        public List<double> Location { get; set; } = new List<double>();

        [JsonProperty("rotationZ")]
        public double RotationZ { get; set; }

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class BeamDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("levelId")]
        public string LevelId { get; set; } = string.Empty;

        [JsonProperty("startPoint")]
        public List<double> StartPoint { get; set; } = new List<double>();

        [JsonProperty("endPoint")]
        public List<double> EndPoint { get; set; } = new List<double>();

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class FloorDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("levelId")]
        public string LevelId { get; set; } = string.Empty;

        [JsonProperty("elevation")]
        public double Elevation { get; set; }

        [JsonProperty("boundary")]
        public List<List<double>> Boundary { get; set; } = new List<List<double>>();

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class CeilingDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("levelId")]
        public string LevelId { get; set; } = string.Empty;

        [JsonProperty("elevation")]
        public double Elevation { get; set; }

        [JsonProperty("boundary")]
        public List<List<double>> Boundary { get; set; } = new List<List<double>>();

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class RoomDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("name")]
        public string Name { get; set; } = string.Empty;

        [JsonProperty("levelId")]
        public string LevelId { get; set; } = string.Empty;

        [JsonProperty("center")]
        public List<double> Center { get; set; } = new List<double>();

        [JsonProperty("boundaryPolygon")]
        public List<List<double>> BoundaryPolygon { get; set; } = new List<List<double>>();

        [JsonProperty("areaSqm")]
        public double AreaSqm { get; set; }

        [JsonProperty("perimeterM")]
        public double PerimeterM { get; set; }

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }

    public class DirectShapeDto
    {
        [JsonProperty("id")]
        public string Id { get; set; } = string.Empty;

        [JsonProperty("category")]
        public string Category { get; set; } = "GenericModel";

        [JsonProperty("levelId")]
        public string? LevelId { get; set; }

        [JsonProperty("boundingBoxMin")]
        public List<double> BoundingBoxMin { get; set; } = new List<double>();

        [JsonProperty("boundingBoxMax")]
        public List<double> BoundingBoxMax { get; set; } = new List<double>();

        [JsonProperty("meshVertices")]
        public List<List<double>> MeshVertices { get; set; } = new List<List<double>>();

        [JsonProperty("meshTriangles")]
        public List<List<int>> MeshTriangles { get; set; } = new List<List<int>>();

        [JsonProperty("confidence")]
        public double Confidence { get; set; }
    }
}
